package com.example.arborscan_app

import org.junit.Assert.*
import org.junit.Test

class SkyCrownTest {
    private val w = 240
    private val h = 300
    private val sky = 0xff9ec6f0.toInt()
    private val dark = 0xff283928.toInt()
    private fun scene(cx: Int = 110, top: Int = 54, withStem: Boolean = true,
                      solid: Boolean = false): IntArray = IntArray(w*h) {
        val x = it%w-cx
        val y = it/w-top
        val foliage = x in -32..32 && y in 0..79 &&
            (solid || (x+32)%4 < 2 && y%4 < 3)
        if (foliage || withStem && x in -2..2 && y in 80..157) dark
        else if (y >= 80) 0xffae9464.toInt() else sky
    }
    private fun gray(im: IntArray) = IntArray(im.size) { im[it] and 255 }

    @Test fun requiresDistinctCrownAndStem() {
        assertNull(SkyCrown.detect(IntArray(w*h) { sky },w,h))
        assertNull(SkyCrown.detect(scene(withStem=false),w,h))
        assertNull(SkyCrown.detect(scene(solid=true),w,h))
        assertNull(SkyCrown.detect(IntArray(w*h) { if (it%w in 122..125) dark else sky },w,h))
        assertNull(SkyCrown.detect(scene(28),w,h))
        val pair = scene(65)
        scene(173).forEachIndexed { i,c -> if (c == dark) pair[i] = c }
        assertNull(SkyCrown.detect(pair,w,h))
    }

    @Test fun locationsAreImageRelative() {
        for (x in listOf(68,110,174)) {
            val crown = SkyCrown.detect(scene(x),w,h)!!
            assertEquals(4,crown.points.size)
            assertEquals(x.toDouble(),crown.points.first()[0]*(w-1),2.01)
            assertTrue(crown.points.zipWithNext().all { it.first[1] > it.second[1] })
            assertEquals(54.0,crown.points.last()[1]*(h-1),.01)
            assertEquals(0,crown.mask[0])
        }
    }

    @Test fun tracksExtremumAcrossRapidLeafChangesAndRecoversAfterOcclusion() {
        val crown = SkyCrown.detect(scene(),w,h)!!
        val g = gray(scene())
        fun withLeaf(x: Int): IntArray = g.clone().also {
            for (y in 47..54) for (a in x-2..x) it[y*w+a] = 45
            it[42*w+x+1] = 0 // isolated speck
        }
        for (x in listOf(86,135,90)) {
            val tip = crown.tip(withLeaf(x),null)!!
            assertEquals(x.toDouble(),tip.x*(w-1),.01)
            assertEquals(47.0,tip.y*(h-1),.01)
        }
        assertNull(crown.tip(IntArray(w*h) { 210 },null))
        assertNull(crown.tip(IntArray(w*h) { 20 },null))
        assertNull(crown.tip(g,CameraShift(-110.0,0.0,5)))
        assertNotNull(crown.tip(withLeaf(114),CameraShift(3.0,2.0,5)))
    }
}