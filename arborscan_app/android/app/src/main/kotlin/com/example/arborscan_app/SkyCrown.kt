package com.example.arborscan_app

import kotlin.math.*

/** A conservative fallback for one unobstructed, sparse crown against open sky.
 * A contour extremum is NOT a persistent material point on a branch. */
internal class SkyCrown private constructor(
    private val w: Int, private val h: Int, private val cx: Int, private val top: Int,
    private val span: Int, val mask: IntArray, val points: List<List<Double>>
) {
    // Limit the search relative to the original crown, never the last leaf.
    // Reacquire after a gap without extrapolating through it.
    fun tip(gray: IntArray, shift: CameraShift?): SwayPoint? =
        extremum(gray, w, h, cx + (shift?.x?.roundToInt() ?: 0),
            top + (shift?.y?.roundToInt() ?: 0), span)

    companion object {
        private fun extremum(g: IntArray, w: Int, h: Int, x: Int, y: Int, span: Int): SwayPoint? {
            val left = x - span * 2 / 3
            val right = x + span * 2 / 3
            val start = y - span / 4
            val end = y + span / 3
            if (left < 1 || right >= w - 1 || start < 1 || end + 4 >= h) return null
            val sky = (left..right step 3).map { g[start*w + it] }.sorted()
            val light = sky[sky.size/2]
            if (light < 85 || sky[sky.size/8] < light - 28) return null
            val local = (left..right step 3).map { g[y*w + it] }.sorted()
            val threshold = min(122, local[local.size*2/3] * 4 / 5)
            // Among equal heights take the rightmost pixel. Require a small cluster
            // under the edge, so a hot pixel or compression speck is insufficient.
            for (row in start..end) for (col in right downTo left) {
                val i = row*w + col
                if (g[i] >= threshold) continue
                var support = 0
                for (dy in 1..4) for (dx in -1..1)
                    if (g[i+dy*w+dx] < threshold) support++
                if (support >= 3) {
                    if (row == start || col == left || col == right) return null
                    return SwayPoint(col.toDouble()/(w-1), row.toDouble()/(h-1))
                }
            }
            return null
        }

        fun detect(rgb: IntArray, w: Int, h: Int): SkyCrown? {
            if (min(w,h) < 96 || rgb.size != w*h) return null
            val gray = IntArray(rgb.size) { i ->
                val c = rgb[i]
                ((c shr 16 and 255)*77 + (c shr 8 and 255)*150 + (c and 255)*29) shr 8
            }
            // Group fragments of foliage separated by a few sky pixels.
            val cell = max(3, min(w,h)/60)
            val cols = (w+cell-1)/cell
            val bins = IntArray(cols*((h+cell-1)/cell))
            val leaf = BooleanArray(rgb.size)
            for (y in cell until h*3/4) {
                val row = y*w
                val mid = (w/10 until w-w/10 step 4).map { gray[row+it] }.sorted()
                val light = mid[mid.size*2/3]
                if (light < 95) continue
                var sky = 0
                var blueSky = 0
                for (x in 0 until w) {
                    val c = rgb[row+x]
                    val blue = c and 255
                    if (gray[row+x] >= light-22 && blue >= max(c shr 16 and 255, c shr 8 and 255)-6)
                        sky++
                    if (blue > (c shr 16 and 255)+24 && blue >= (c shr 8 and 255)+8)
                        blueSky++
                }
                if (sky < w/2 || blueSky in w/10..w*2/3 && light < 190) continue
                for (x in cell until w-cell) {
                    val i = row+x
                    if (gray[i] < light-28 && (rgb[i] and 255) < min(165,light-8)) {
                        leaf[i] = true
                        bins[(y/cell)*cols+x/cell]++
                    }
                }
            }
            val queue = IntArray(bins.size)
            var biggest = 0
            var second = 0
            var group = 0
            var winner = 0
            for (seed in bins.indices) {
                if (bins[seed] < 2) continue
                group--
                queue[0] = seed
                var size = bins[seed]
                bins[seed] = group
                var n = 1
                var head = 0
                while (head < n) {
                    val b = queue[head++]
                    for (dy in -1..1) for (dx in -1..1) {
                        val j = b + dy*cols + dx
                        if (j !in bins.indices || bins[j] < 2 || abs(j%cols-b%cols)>1) continue
                        queue[n++] = j
                        size += bins[j]
                        bins[j] = group
                    }
                }
                if (size > biggest) {
                    second = biggest
                    biggest = size
                    winner = group
                } else second = max(second,size)
            }
            if (biggest < w*h/1000 || second > biggest*.55) return null
            var left = w
            var right = 0
            var top = h
            var bottom = 0
            val mask = IntArray(w*h)
            val tint = 0x7233f7ac
            for (i in leaf.indices) {
                if (!leaf[i]) continue
                val x = i%w
                val y = i/w
                if (bins[y/cell*cols+x/cell] != winner) continue
                mask[i] = tint
                left = min(left,x)
                right = max(right,x)
                top = min(top,y)
                bottom = max(bottom,y)
            }
            val span = right-left+1
            val depth = bottom-top+1
            if (span < 5*cell || depth < 6*cell || depth.toDouble() !in span*.55..span*2.7 ||
                biggest.toDouble()/(span*depth) !in 0.06..0.68) return null
            val cx = (left+right)/2
            val peak = extremum(gray,w,h,cx,top,span) ?: return null
            if (abs(peak.y*(h-1)-top) > span*.12) return null

            // Confirm a sustained narrow dark ridge below the crown, with brighter
            // pixels on both sides. A pole, a floating patch or a roof alone fails.
            val arm = max(3,span/13)
            val from = bottom+1
            val to = min(h-1,bottom+span)
            if (to-from < span/2) return null
            fun ridge(x: Int, y: Int): Int {
                val i = y*w+x
                return min(gray[i-arm],gray[i+arm])-gray[i]
            }
            val trunk = (cx-span/3..cx+span/3).maxBy { x ->
                (from..to).sumOf { y -> ridge(x,y).coerceIn(0,55) }
            }
            if ((from..to).count { ridge(trunk,it) >= 15 } < (to-from)*.55) return null
            val foot = to
            for (y in from..foot) for (x in trunk-arm/2..trunk+arm/2)
                if (ridge(x,y) > 8) mask[y*w+x] = tint
            val branch = mask.indices.filter { mask[it]!=0 && it/w<=bottom }.minBy {
                abs(it%w-trunk)+abs(it/w-(bottom-depth/4))
            }
            fun point(x: Int,y: Int) = listOf(x.toDouble()/(w-1),y.toDouble()/(h-1))
            val points = listOf(point(trunk,foot-cell),point(trunk,(bottom+foot)/2),
                point(branch%w,branch/w),listOf(peak.x,peak.y))
            return SkyCrown(w,h,cx,top,span,mask,points)
        }
    }
}