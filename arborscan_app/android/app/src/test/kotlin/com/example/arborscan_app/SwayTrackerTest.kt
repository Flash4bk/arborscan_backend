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
}
