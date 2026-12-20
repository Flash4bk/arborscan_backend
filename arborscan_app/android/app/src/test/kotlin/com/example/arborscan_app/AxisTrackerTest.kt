package com.example.arborscan_app

import org.junit.Assert.*
import org.junit.Test
import kotlin.math.*

class AxisTrackerTest {
    private val w=230
    private val h=300
    private val seeds=listOf(232,182,115,42).map { SwayPoint(110.0/(w-1),it.toDouble()/(h-1)) }
    private fun scene(dx:Int=0, hide:Boolean=false)=motionLuma(IntArray(w*h) {
        val x=it%w-dx
        val y=it/w
        when {
            y>115 && x in 106..114 && !hide -> 35
            y in 40..110 && x in 65..153 -> 45+(x*19+y*y*11)%140
            else -> 215
        }
    },w,h)

    @Test fun noAxisWithoutIndependentStemProfiles(){
        assertNull(AxisTracker.create(scene(hide=true),w,h,seeds,null))
        assertNull(AxisTracker.create(scene(),w,h,seeds.reversed(),null))
        assertNull(AxisTracker.create(scene(),w,h,seeds.take(3),null))
    }

    @Test fun followsCameraWithoutIntegratingDriftAndRecovers(){
        val t=AxisTracker.create(scene(),w,h,seeds,null)!!
        val a=t.next(scene(),null,true)
        assertEquals(9,a.size)
        val hidden=t.next(scene(hide=true),null,false)
        assertTrue(hidden.all{it==null})
        for(dx in listOf(4,-3,0)){
            val b=t.next(scene(dx),CameraShift(dx.toDouble(),0.0,6),false)
            for(i in 0..8) assertEquals(a[i]!![0]+dx,b[i]!![0],.02)
        }
    }

    @Test fun crownMarkersAreSeparatedAndInsideMask(){
        val g=scene()
        val rows=AxisTracker.create(g,w,h,seeds){x,y->x in 65..153 && y in 40..110}!!.next(g,null,true)
        assertTrue(rows.size in 12..15)
        for(i in 9 until rows.size){
            val p=rows[i]!!
            assertTrue(p[0] in 64.9..153.1 && p[1] in 39.9..110.1)
            for(j in 9 until i){
                val q=rows[j]!!
                assertTrue(hypot(p[0]-q[0],p[1]-q[1])>=18.0)
            }
        }
    }
}
