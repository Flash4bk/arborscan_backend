package com.example.arborscan_app
import java.io.*
import kotlin.math.*
import java.util.concurrent.Executors

private const val w=360
private const val h=640
private const val n=w*h

private fun ByteArray.luma()=IntArray(n){ this[it].toInt() and 255 }
private fun shifted(g:IntArray, displacement:(Int)->Double):IntArray {
    val result=IntArray(n)
    for (y in 0 until h) {
        val dx=displacement(y)
        for (x in 0 until w) {
            val pos=(x-dx).coerceIn(0.0,w-1.0)
            val a=pos.toInt()
            val b=min(w-1,a+1)
            result[y*w+x]=((1-(pos-a))*g[y*w+a]+(pos-a)*g[y*w+b]).roundToInt()
        }
    }
    return result
}

private fun process(file:File) {
    file.inputStream().buffered(2*n).use { stream ->
        val bytes=stream.readNBytes(3*n)
        val rgb=IntArray(n){ j -> ((bytes[j*3].toInt() and 255) shl 16) or
            ((bytes[j*3+1].toInt() and 255) shl 8) or (bytes[j*3+2].toInt() and 255) }
        val tree=checkNotNull(SkyCrown.detect(rgb,w,h))
        val pts=tree.points.map { SwayPoint(it[0],it[1]) }
        val inside={x:Int,y:Int->tree.mask[y*w+x]!=0}
        val buffer=ByteArray(n)
        fun gray():IntArray { check(stream.readNBytes(buffer,0,n)==n);return buffer.luma() }
        var image0=IntArray(0)
        fun export(label:String, runs:Int) {
            val tracks=List(3){ AdaptiveTrack(w,h) }
            var multi:AxisTracker?=null
            var bg:BackgroundMotion?=null
            val lower=pts[0].y*(h-1)
            val length=min(1.65*(lower-pts[1].y*(h-1)),.85*(lower-pts[2].y*(h-1)))
            File("results",file.nameWithoutExtension+label+".jsonl").printWriter().use { out ->
                for (j in 0 until runs) {
                    val real=label==""
                    val angle=j*PI/6
                    val camera=if(real) 0.0 else (2*sin(2*angle)).roundToInt().toDouble()
                    val bend=if(real || j<=12) 0.0 else 6*sin(angle)
                    val leaves=if(real) 0.0 else 4*sin(3*angle)
                    val decoded=if(real) gray() else shifted(image0) { y ->
                        val t=((lower-y)/length).coerceIn(0.0,1.0)
                        val wind=((lower-length-6-y)/18).coerceIn(0.0,1.0)
                        camera + bend*t*t + leaves*wind
                    }
                    if(real) gray() // skip the uncompressed sensitivity check
                    val gray=motionLuma(decoded,w,h)
                    if (j==0) {
                        if(real) image0=decoded
                        multi=AxisTracker.create(gray,w,h,pts,inside)
                        bg=BackgroundMotion(w,h,gray) { x,y ->
                            inside(x,y) || pts.any { hypot(it.x-x.toDouble()/w,it.y-y.toDouble()/h)<.10 }
                        }
                    }
                    val shift=if(!real || j==0) CameraShift(camera,0.0,0) else bg!!.measure(gray)
                    val normal=tracks.mapIndexed { i,t -> t.next(gray,if(j==0) pts[i] else null,shift)?.values() }
                    val base=if(j==0) pts[3] else tree.tip(decoded,shift)
                    val current=if(j==0) pts[3] else tree.tip(decoded,shift)
                    val axis=multi?.next(gray,shift,j==0)
                    out.println(listOf(normal,base?.values(),current?.values(),axis,
                        shift?.let{listOf(it.x,it.y)},listOf(lower,length,camera,bend,leaves)))
                }
            }
        }
        export("",480)
        check(stream.read()==-1)
        export("-control",25)
        println(file.name)
    }
}
fun main(args:Array<String>){
    File("results").mkdirs()
    val pool=Executors.newFixedThreadPool(3)
    try{
        File("raw").listFiles()!!.filter{it.extension=="bin"}.sorted().take(args.firstOrNull()?.toInt()?:20)
            .map{f-> pool.submit { process(f) }}.forEach{it.get()}
    }finally{pool.shutdown()}
}
