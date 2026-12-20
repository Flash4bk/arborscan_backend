package com.example.arborscan_app

import kotlin.math.*

// Suppress the high-frequency flicker of leaves and compression noise.
// A separable five-pixel box keeps the geometry and sampling grid unchanged.
fun motionLuma(input:IntArray,w:Int,h:Int):IntArray {
    require(input.size==w*h && min(w,h)>=5)
    val tmp=IntArray(input.size)
    val out=IntArray(input.size)
    for (y in 0 until h) {
        val base=w*y
        var sum=input[base]*3+input[base+1]+input[base+2]
        for (x in 0 until w) {
            tmp[base+x]=sum
            sum+=input[base+min(w-1,x+3)]-input[base+max(0,x-2)]
        }
    }
    for (x in 0 until w) {
        var sum=tmp[x]*3+tmp[x+w]+tmp[x+2*w]
        for (y in 0 until h) {
            out[y*w+x]=(sum+12)/25
            sum+=tmp[x+min(h-1,y+3)*w]-tmp[x+max(0,y-2)*w]
        }
    }
    return out
}

/** Patch registration on the display grid. References stay tied to a measured frame. */
private class Patch(image: IntArray, w: Int, x: Int, y: Int, val r: Int) {
    private val n = 2*r+1
    private val data = IntArray(n*n) { image[(y-r+it/n)*w+x-r+it%n] }
    private val mean = data.average()
    private val energy = data.sumOf { (it-mean)*(it-mean) }
    val usable = energy > data.size*20.0

    fun score(im: IntArray, w: Int, x: Int, y: Int): Double {
        if (!usable || x<r || y<r || x+r>=w || y+r>=im.size/w) return -1.0
        var sum=0
        var sq=0
        var dot=0
        var k=0
        for (j in y-r..y+r) {
            var i=j*w+x-r
            repeat(n) {
                val v=im[i++]
                sum+=v
                sq+=v*v
                dot+=v*data[k++]
            }
        }
        val e=sq-sum.toDouble()*sum/data.size
        return if (e<16*data.size) -1.0 else
            ((dot-mean*sum)/sqrt(e*energy)).coerceIn(-1.0,1.0)
    }
}

private fun subpixel(left:Double, center:Double, right:Double):Double {
    val d=2*center-left-right
    return if (d<1e-6 || min(left,right)<0) 0.0 else ((right-left)*0.5/d).coerceIn(-0.5,0.5)
}

// Small eigenvalue of the gradient matrix rejects flat patches and plain edges.
internal fun corner(im:IntArray,w:Int,x:Int,y:Int):Double {
    var a=0.0
    var b=0.0
    var c=0.0
    for (j in y-4..y+4 step 2) for (i in x-4..x+4 step 2) {
        val p=j*w+i
        val u=im[p-1]-im[p+1]
        val v=im[p-w]-im[p+w]
        a+=u*u
        b+=u*v
        c+=v*v
    }
    return (a+c-hypot(a-c,2*b))/50
}

/** Three distinct dark arms on concentric rings suggest a fork against a lighter sky. */
private val rings = listOf(6,10).map { r ->
    List(32) { i -> Pair((r*cos(i*PI/16)).roundToInt(),(r*sin(i*PI/16)).roundToInt()) }
}
internal fun forkScore(im:IntArray,w:Int,x:Int,y:Int):Int {
    return rings.count { ring ->
        val v=ring.map { (dx,dy) -> im[(y+dy)*w+x+dx] }
        val low=v.min()
        val high=v.max()
        val t=low+(high-low)*0.45
        high-low>=35 && im[y*w+x]<t &&
            v.indices.count { v[it]<t && v[(it+1)%32]<t && v[(it+31)%32]>=t }==3
    }
}

/** Refine the centres of mask slices using contrast, branch shape and repeatability. */
fun stableLandmarks(frames:List<IntArray>, w:Int,h:Int, seeds:List<List<Double>>,
                    inside:(Int,Int)->Boolean):List<List<Double>> {
    val filtered=frames.map { motionLuma(it,w,h) }
    val first=filtered.first()
    val span=abs(seeds.first()[1]-seeds.last()[1])*h
    return seeds.mapIndexed { id,p ->
        val cx=(p[0]*(w-1)).roundToInt()
        val cy=(p[1]*(h-1)).roundToInt()
        val rx=(span*if(id<2) .045 else .17).roundToInt().coerceIn(5,48)
        val ry=(span*if(id<2) .05 else .105).roundToInt().coerceIn(5,38)
        var best=0.0
        var chosen=p
        for (y in max(11,cy-ry)..min(h-12,cy+ry) step 2)
            for (x in max(11,cx-rx)..min(w-12,cx+rx) step 2) {
                if (!inside(x,y)) continue
                val strength=corner(first,w,x,y)
                if (strength<42) continue
                val ref=Patch(first,w,x,y,10)
                val repeatability=filtered.drop(1).minOfOrNull { f ->
                    var peak=-1.0
                    for (dy in -5..5) for (dx in -5..5)
                        peak=max(peak,ref.score(f,w,x+dx,y+dy))
                    peak
                } ?: 1.0
                if(repeatability<.56) continue
                val d=hypot((x-cx).toDouble()/rx,(y-cy).toDouble()/ry)
                val score=repeatability*2.7 + min(1.0,sqrt(strength)/85) +
                    (if(id>0) .32*forkScore(first,w,x,y) else 0.0) - d*.48
                if (score>best) {
                    best=score
                    chosen=listOf(x.toDouble()/(w-1),y.toDouble()/(h-1))
                }
            }
        chosen
    }
}

data class CameraShift(val x:Double,val y:Double,val support:Int)
private data class Ref(val x:Int,val y:Int,val patch:Patch)
private fun List<Double>.median():Double {
    val s=sorted()
    return (s[(size-1)/2]+s[size/2])*.5
}

/** Direct to frame zero avoids cumulative drift. Only report consensus from separated tiles. */
class BackgroundMotion(private val w:Int, private val h:Int, first:IntArray,
                       excluded:(Int,Int)->Boolean) {
    private val refs=mutableListOf<Ref>()
    init {
        for (j in 0..3) for (i in 0..4) {
            var best=42.0
            var ref:Ref?=null
            for (y in max(10,j*h/4)..min(h-11,(j+1)*h/4-1) step 5)
                for (x in max(10,i*w/5)..min(w-11,(i+1)*w/5-1) step 5) {
                    if (excluded(x,y)) continue
                    val c=corner(first,w,x,y)
                    if(c>best) {
                        best=c
                        ref=Ref(x,y,Patch(first,w,x,y,6))
                    }
                }
            ref?.let { refs.add(it) }
        }
    }
    private var px=0
    private var py=0
    fun measure(im:IntArray):CameraShift? {
        val votes=refs.mapNotNull { (x,y,p) ->
            fun at(a:Int,b:Int)=p.score(im,w,x+a,y+b)
            var high=-1.0
            var dx=px
            var dy=py
            fun check(a:Int,b:Int) {
                val s=at(a,b)
                if (s>high) { high=s; dx=a; dy=b }
            }
            check(0,0)
            for (a in px-3..px+3) for (b in py-3..py+3) check(a,b)
            if (high<.76) {
                for (a in -10..10 step 2) for (b in -10..10 step 2) check(a,b)
                val u=dx
                val v=dy
                for (a in u-1..u+1) for (b in v-1..v+1) check(a,b)
            }
            if (high<.72) null else Pair(Pair(x,y),Pair(
                dx+subpixel(at(dx-1,dy),high,at(dx+1,dy)),
                dy+subpixel(at(dx,dy-1),high,at(dx,dy+1))))
        }
        if (votes.size<4) return null
        val x=votes.map{it.second.first}.median()
        val y=votes.map{it.second.second}.median()
        val good=votes.filter { hypot(it.second.first-x,it.second.second-y)<1.25 }
        if (good.size<4 || good.size*2<=votes.size ||
            good.maxOf{it.first.first}-good.minOf{it.first.first}<w*.22 ||
            good.maxOf{it.first.second}-good.minOf{it.first.second}<h*.18) return null
        val dx=good.map{it.second.first}.median()
        val dy=good.map{it.second.second}.median()
        if(abs(dx)>16 || abs(dy)>16) return null
        px=dx.roundToInt()
        py=dy.roundToInt()
        return CameraShift(dx,dy,good.size)
    }
}

/** A confirmed manual point is the only way to replace the long-term template.
 * A missing frame stays missing even when a later frame matches again. */
class AdaptiveTrack(private val w:Int,private val h:Int) {
    private val radius=14
    private var anchor:Patch?=null
    private var recent:Patch?=null
    private var x=0
    private var y=0
    // The sample window is centred on an integer pixel. Keep the tap offset
    // through every match so a stationary point never jumps to the pixel centre.
    private var offsetX=0.0
    private var offsetY=0.0
    private var shift:CameraShift?=null
    private var lost=0
    var recoveries=0
        private set
    fun next(im:IntArray, edit:SwayPoint?,camera:CameraShift?):SwayPoint? {
        require(im.size==w*h)
        if (edit!=null) {
            require(edit.x in 0.0..1.0 && edit.y in 0.0..1.0)
            x=(edit.x*(w-1)).roundToInt()
            y=(edit.y*(h-1)).roundToInt()
            offsetX=edit.x*(w-1)-x
            offsetY=edit.y*(h-1)-y
            anchor=if(x in radius until w-radius && y in radius until h-radius)
                Patch(im,w,x,y,radius) else null
            recent=anchor
            shift=camera
            lost=0
            return edit
        }
        val ref=anchor ?: return null
        val prev=recent ?: return null
        if(!ref.usable || lost>16) return null
        val cx=x+(if(camera!=null && shift!=null) (camera.x-shift!!.x).roundToInt() else 0)
        val cy=y+(if(camera!=null && shift!=null) (camera.y-shift!!.y).roundToInt() else 0)
        var bx=cx
        var by=cy
        var high=-1.0
        var second=-1.0
        fun score(a:Int,b:Int):Double {
            val s=ref.score(im,w,a,b)
            if (s < (if (lost != 0) .68 else .32)) return -1.0
            val t=prev.score(im,w,a,b)
            if(t < (if (lost != 0) .46 else .39)) return -1.0
            val weight=if(lost>0) .75 else .39
            return s*weight+t*(1-weight)-.00065*((a-cx)*(a-cx)+(b-cy)*(b-cy))
        }
        fun search(a:Int,b:Int) {
            val s=score(a,b)
            val apart=abs(a-bx)>3 || abs(b-by)>3
            if(s>high) {
                if(apart) second=max(second,high)
                bx=a; by=b; high=s
            } else if (apart) second=max(second,s)
        }
        for (dy in -3..3) for (dx in -3..3) search(cx+dx,cy+dy)
        if (high<.84 || lost>0) {
            val r=if(lost>0) 16 else 12
            for (dy in -r..r step 2) for (dx in -r..r step 2) search(cx+dx,cy+dy)
            val u=bx
            val v=by
            for(dy in -1..1) for(dx in -1..1) search(u+dx,v+dy)
        }
        if(high < (if (lost != 0) .70 else .53) || (lost>0 && high-second<.055)) {
            lost++
            return null
        }
        if(lost>0) recoveries++
        lost=0
        x=bx; y=by; shift=camera
        if(high>=.57) recent=Patch(im,w,x,y,radius)
        val u=x+subpixel(score(x-1,y),high,score(x+1,y))
        val v=y+subpixel(score(x,y-1),high,score(x,y+1))
        return SwayPoint((u+offsetX)/(w-1),(v+offsetY)/(h-1),high)
    }
}
