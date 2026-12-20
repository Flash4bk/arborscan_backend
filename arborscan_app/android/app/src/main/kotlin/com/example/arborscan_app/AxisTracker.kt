package com.example.arborscan_app

import kotlin.math.*

/** Independent of the four editable landmarks. Preview pixels, relative to
 * the first frame. Stem features constrain horizontal translation only. */
internal class AxisTracker private constructor(
    private val w: Int, private val h: Int,
    private val levels: List<Strip?>, private val branches: List<SwayPoint>
) {
    private val patches = branches.map { AdaptiveTrack(w,h) }

    fun next(gray: IntArray, camera: CameraShift?, first: Boolean): List<List<Double>?> {
        val stem = levels.map { it?.position(gray,w,h,camera,first) }
        return stem + patches.mapIndexed { i,tracker ->
            val p = tracker.next(gray,if (first) branches[i] else null,camera)
            p?.takeIf { it.score >= .60 }?.let { listOf(it.x*(w-1),it.y*(h-1)) }
        }
    }

    private class Strip(val x: Int, val y: Int, val width: Int, image: IntArray, w: Int) {
        // Correlate a cross-section averaged over seven rows, directly to frame zero.
        private fun column(g: IntArray, i: Int, stride: Int): Double {
            var sum = 0
            for (j in -3..3) sum += g[i + j*stride]
            return sum / 7.0
        }

        private val ref = DoubleArray(2*width+1) { column(image,y*w+x-width+it,w) }
        private val mean = ref.average()
        private val energy = ref.sumOf { (it-mean)*(it-mean) }
        val usable = energy > 30*ref.size && run {
            val center = ref.sliceArray(width-2..width+2).average()
            val a = ref.take(3).average()-center
            val b = ref.takeLast(3).average()-center
            a*b > 0 && min(abs(a),abs(b)) >= 8
        }

        fun position(g: IntArray,w: Int,h: Int,c: CameraShift?,first: Boolean): List<Double>? {
            if (first) return listOf(x.toDouble(),y.toDouble())
            val cy = y+(c?.y?.roundToInt() ?: 0)
            if (cy !in 3 until h-3) return null
            val radius = (width+4).coerceIn(10,24)
            val cx = x+(c?.x?.roundToInt() ?: 0)
            val start = max(width,cx-radius)
            val end = min(w-width-1,cx+radius)
            if (end-start < 4) return null
            val row = DoubleArray(end-start+ref.size) { column(g,cy*w+start-width+it,w) }
            val scores = DoubleArray(end-start+1) { offset ->
                var a = 0.0
                var b = 0.0
                var dot = 0.0
                for (i in ref.indices) {
                    val v = row[offset+i]
                    a += v
                    b += v*v
                    dot += v*ref[i]
                }
                val e = b-a*a/ref.size
                if (e<16*ref.size) -1.0 else (dot-mean*a)/sqrt(energy*e)
            }
            val peak = scores.indices.maxBy { scores[it] }
            val best = scores[peak]
            if (peak == 0 || peak == scores.lastIndex || best < .78) return null
            if (scores.indices.any { abs(it-peak)>3 && scores[it] > best-.04 }) return null
            val l = scores[peak-1]
            val r = scores[peak+1]
            val denom = 2*best-l-r
            if (denom < 1e-6) return null
            val sub = (.5*(r-l)/denom).coerceIn(-.5,.5)
            return listOf(start+peak+sub,cy.toDouble())
        }
    }

    companion object {
        fun create(g: IntArray, w: Int, h: Int, seeds: List<SwayPoint>,
                   mask: ((Int,Int)->Boolean)?): AxisTracker? {
            if (seeds.size != 4 || g.size != w*h) return null
            val xs = seeds.map { it.x*(w-1) }
            val ys = seeds.map { it.y*(h-1) }
            val stem = ys[0]-ys[1]
            val extent = ys[0]-ys[3]
            if (stem < 14 || extent < 65 || ys[2] >= ys[1] || ys[3] >= ys[2] ||
                abs(xs[1]-xs[0]) > stem*.55) return null
            // Point 3 can be on a branch. Stay below the crown.
            val length = min(1.65*stem,.85*(ys[0]-ys[2]))
            if (length < 40) return null
            val radius = (extent*.05).roundToInt().coerceIn(8,20)
            val levels = List(9) { j ->
                val distance = j*length/8
                val x = (xs[0]+distance*(xs[1]-xs[0])/stem).roundToInt()
                val y = (ys[0]-distance).roundToInt()
                if (x !in radius until w-radius || y !in 3 until h-3) null
                else Strip(x,y,radius,g,w).takeIf { it.usable }
            }
            if (levels.chunked(3).any { band -> band.count { it!=null } < 2 }) return null
            val features = mutableListOf<Triple<Int,Int,Double>>()
            val margin = 15
            val dx = (extent*.26).roundToInt()
            val center = ((xs[2]+xs[3])/2).roundToInt()
            val minY = (ys[3]+.05*extent).roundToInt()
            val maxY = (ys[2]-.03*extent).roundToInt()
            val anchors = mutableListOf<SwayPoint>()
            // Without a mask, do not label unrelated features as foliage.
            if (mask != null) {
                for (y in max(margin,minY)..min(h-1-margin,maxY) step 3)
                    for (x in max(margin,center-dx)..min(w-1-margin,center+dx) step 3) {
                        if (!mask(x,y)) continue
                        val score = corner(g,w,x,y)
                        if (score >= 40) features.add(Triple(x,y,sqrt(score)+12*forkScore(g,w,x,y)))
                    }
                val space = max(18.0,extent*.097)
                for ((x,y) in features.sortedByDescending { it.third }) {
                    if (anchors.any { hypot(it.x*(w-1)-x,it.y*(h-1)-y)<space }) continue
                    anchors += SwayPoint(x.toDouble()/(w-1),y.toDouble()/(h-1))
                    if (anchors.size == 6) break
                }
            }
            return AxisTracker(w,h,levels,anchors)
        }
    }
}
