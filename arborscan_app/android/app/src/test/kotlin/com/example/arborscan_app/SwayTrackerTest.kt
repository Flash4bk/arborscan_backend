package com.example.arborscan_app

import org.junit.Assert.*
import org.junit.Test

class SwayTrackerTest {
    private val w=96
    private val h=72
    private val start=SwayPoint(42.0/(w-1),30.0/(h-1))
    private fun scene(dx:Int,dy:Int,bright:Int=0)=IntArray(w*h) {
        val x=it%w-dx
        val y=it/w-dy
        if(x in 31..53 && y in 19..41) (x*23 + y*y*37+x*y)%172 + bright else 60
    }
    @Test fun followsFeatureAndRejectsOcclusionUntilHumanCorrection() {
        val t=SwayTracker(w,h)
        assertEquals(start,t.next(scene(0,0),start))
        for (i in 1..5) {
            val p=t.next(scene(2*i,-2*i,10*i),null)!!
            assertEquals(42.0+2*i,p.x*(w-1),0.3)
            assertEquals(30.0-2*i,p.y*(h-1),0.3)
        }
        assertNull(t.next(IntArray(w*h){100},null))
        assertNull(t.next(scene(0,0),null))
        assertEquals(start,t.next(scene(0,0),start))
        assertNotNull(t.next(scene(-2,2),null))
    }
    @Test fun blankAndUninitializedPointsStayMissing() {
        val t=SwayTracker(w,h)
        val sky=IntArray(w*h){225}
        assertNull(t.next(sky,null))
        t.next(sky,SwayPoint(1.0,0.0))
        assertNull(t.next(sky,null))
    }
    @Test fun lowBranchesDoNotDisplaceTheStem() {
        val mask=IntArray(100*100)
        for(y in 0..99) for(x in 0..99) {
            if(x in 48..52 || y<60 || (y in 65..93 && x in 3..35)) mask[y*100+x]=1
        }
        val points=treeLandmarks(mask,100,100,0,99)
        for (pt in points.take(2)) assertTrue(pt.first() in 0.48..0.53)
    }

    @Test fun occlusionIsNotInterpolatedAndOriginalIsRecovered() {
        val t=AdaptiveTrack(w,h)
        t.next(scene(0,0),start,null)
        assertNull(t.next(IntArray(w*h){100},null,null))
        assertNull(t.next(IntArray(w*h){100},null,null))
        val found=t.next(scene(2,-1),null,null)!!
        assertEquals(44.0,found.x*(w-1),.3)
        assertEquals(29.0,found.y*(h-1),.3)
        assertEquals(1,t.recoveries)
        repeat(18){assertNull(t.next(IntArray(w*h),null,null))}
        assertNull(t.next(scene(0,0),null,null))
        assertEquals(start,t.next(scene(0,0),start,null))
    }

    @Test fun translationWithMovingForegroundAndBlankBackground() {
        val width=240
        val height=180
        val original=IntArray(width*height){ (it*7+it*it*31+it/width*57) ushr 4 and 255 }
        val model=BackgroundMotion(width,height,original) { x,_ -> x in 75..165 }
        for((dx,dy) in listOf(2 to -3, 4 to -2, 1 to 0, -2 to 2)) {
            val shifted=IntArray(width*height) {
                val x=it%width
                val y=it/width
                if(x in 78..162) 40 else original[((y-dy)*width+x-dx).coerceIn(original.indices)]
            }
            val motion=model.measure(shifted)!!
            assertEquals(dx.toDouble(),motion.x,.18)
            assertEquals(dy.toDouble(),motion.y,.18)
        }
        assertNull(model.measure(IntArray(width*height)))
        assertNull(BackgroundMotion(width,height,original){_,_->true}.measure(original))
    }

    @Test fun stableForkStaysInsideMask() {
        val f=IntArray(w*h){ i ->
            val x=i%w-48
            val y=i/w-26
            if ((y>=0 && kotlin.math.abs(x)<3) ||
                (y<0 && kotlin.math.abs(kotlin.math.abs(x)+y)<3)) 30 else 230
        }
        assertEquals(2,forkScore(f,w,48,26))
        val p=stableLandmarks(listOf(f,f),w,h,listOf(listOf(.5,.85),listOf(.5,.35)),{x,y->x in 45..52 && y in 23..29})
        assertTrue(p.last()[1] in .32.. .41)
        assertTrue(p.last()[0] in .47.. .55)
    }

    @Test fun subtractCameraWithoutErasingTreeMotion() {
        val width=240
        val height=180
        val rng=java.util.Random(13)
        val texture=IntArray(width*height){rng.nextInt(225)+10}
        fun render(dx:Int,dy:Int,branch:Int) = IntArray(width*height){i->
            val x=(i%width-dx).coerceIn(0,width-1)
            val y=(i/width-dy).coerceIn(0,height-1)
            val local=if(x in 90..150 && y in 55..125) branch else 0
            texture[y*width+x-local]
        }
        val first=motionLuma(texture,width,height)
        val model=BackgroundMotion(width,height,first){x,_->x in 75..165}
        val track=AdaptiveTrack(width,height)
        track.next(first,SwayPoint(120.0/239,90.0/179),CameraShift(0.0,0.0,0))
        var squared=0.0
        var raw=0.0
        for(i in 1..36) {
            val x=listOf(2,3,1,-1,-3,-1)[i%6]
            val y=listOf(-2,-1,1,2,1,0)[i%6]
            val branch=listOf(0,1,2,1,0,-1,-2,-1)[i%8]
            val frame=motionLuma(render(x,y,branch),width,height)
            val m=model.measure(frame)!!
            val p=track.next(frame,null,m)!!
            val dx=p.x*239-120-branch
            val dy=p.y*179-90
            raw+=dx*dx+dy*dy
            squared+=(dx-m.x)*(dx-m.x)+(dy-m.y)*(dy-m.y)
        }
        val rms=kotlin.math.sqrt(squared/36)
        println("Synthetic translation + local motion, RMS px: raw="+kotlin.math.sqrt(raw/36)+" corrected="+rms)
        assertTrue(rms<.15)
    }

    @Test fun fractionalTapDoesNotMoveOnIdenticalImages() {
        val im=motionLuma(scene(0,0),w,h)
        val p=SwayPoint(42.4/(w-1),29.6/(h-1))
        val t=AdaptiveTrack(w,h)
        t.next(im,p,null)
        repeat(3) {
            val same=t.next(im,null,null)!!
            assertEquals(42.4,same.x*(w-1),.05)
            assertEquals(29.6,same.y*(h-1),.05)
        }
    }
}
