package com.example.arborscan_app

import kotlin.math.*

/** Coordinates refer to the displayed, upright preview. No conversion to SI. */
data class SwayPoint(val x: Double, val y: Double, val score: Double = 1.0) {
    fun values() = listOf(x, y, score)
}

class SwayTracker(private val width: Int, private val height: Int) {
    private val radius = 8
    private var anchor: IntArray? = null
    private var last: IntArray? = null
    private var position: SwayPoint? = null

    private fun patch(image: IntArray, x: Int, y: Int): IntArray {
        val n = 2 * radius + 1
        val out = IntArray(n * n)
        for (row in 0 until n) {
            val p = (y + row - radius) * width + x - radius
            image.copyInto(out, row * n, p, p + n)
        }
        return out
    }

    /** Zero-mean normalized correlation rejects flat sky and tolerates exposure changes. */
    private class Template(val data: IntArray) {
        val mean = data.average()
        val energy = data.sumOf { (it - mean) * (it - mean) }
        fun match(image: IntArray, stride: Int, x: Int, y: Int, r: Int): Double {
            if (energy < 16 * data.size) return -1.0
            var sum = 0
            var squares = 0
            var dot = 0
            var k = 0
            for (j in y-r..y+r) {
                var off = j * stride + x - r
                repeat(2*r+1) {
                    val p = image[off++]
                    sum += p
                    squares += p*p
                    dot += p*data[k++]
                }
            }
            val e = squares - sum.toDouble()*sum/data.size
            if (e < 16 * data.size) return -1.0
            return ((dot - mean*sum)/sqrt(e*energy)).coerceIn(-1.0,1.0)
        }
    }

    // A keyframe restarts only this point. Never fill gaps by repeating a lost position.
    fun next(image: IntArray, correction: SwayPoint?): SwayPoint? {
        require(image.size == width*height)
        val r = radius
        if (correction != null) {
            require(correction.x in 0.0..1.0 && correction.y in 0.0..1.0)
            val x = (correction.x*(width-1)).roundToInt().coerceIn(r,width-r-1)
            val y = (correction.y*(height-1)).roundToInt().coerceIn(r,height-r-1)
            position = correction
            anchor = patch(image,x,y)
            last = anchor
            return correction
        }
        val prev = position ?: return null
        position = null
        val cx = (prev.x*(width-1)).roundToInt().coerceIn(r,width-r-1)
        val cy = (prev.y*(height-1)).roundToInt().coerceIn(r,height-r-1)
        val ref = Template(anchor!!)
        val recent = Template(last!!)
        var bx = cx
        var by = cy
        var best = -1.0
        fun score(x: Int,y: Int): Double {
            if (x !in r until width-r || y !in r until height-r) return -1.0
            val a = recent.match(image,width,x,y,r)
            if (a < 0.40) return -1.0
            val b = ref.match(image,width,x,y,r)
            if (b < 0.30) return -1.0
            return 0.62*a+0.38*b-0.00055*((x-cx)*(x-cx)+(y-cy)*(y-cy))
        }
        fun search(x: Int,y: Int) {
            val s = score(x,y)
            if (s > best) { best = s; bx = x; by = y }
        }
        // Full pixel resolution nearby keeps single-pixel motion of fine branches.
        for (dy in -3..3) for (dx in -3..3) search(cx+dx,cy+dy)
        if (best<.86) {
            for (dy in -12..12 step 2) for (dx in -12..12 step 2) search(cx+dx,cy+dy)
        }
        val mx = bx
        val my = by
        for (dy in -2..2) for (dx in -2..2) search(mx+dx,my+dy)
        if (best < 0.58 || abs(bx-cx)>=12 || abs(by-cy)>=12) return null
        fun offset(a: Double, b: Double): Double {
            if (a<0 || b<0 || 2*best-a-b<1e-6) return 0.0
            return (0.5*(b-a)/(2*best-a-b)).coerceIn(-0.5,0.5)
        }
        val x = bx + offset(score(bx-1,by),score(bx+1,by))
        val y = by + offset(score(bx,by-1),score(bx,by+1))
        last = patch(image,bx,by)
        position = SwayPoint(x/(width-1),y/(height-1),best)
        return position
    }
}


// Seed the stem from the foot of the mask. A horizontal median alone can jump
// from the trunk to an overhanging branch or a disconnected patch of foliage.
fun treeLandmarks(mask: IntArray, w: Int, h: Int, top: Int, bottom: Int): List<List<Double>> {
    val rows = (top..bottom).associateWith { y ->
        (0 until w).filter { x -> mask[y*w+x] != 0 }
    }.filterValues { it.isNotEmpty() }
    val span = bottom-top
    val foot = rows.filterKeys { it >= bottom-max(1,span/20) }.values.flatten().sorted()
    var axis = foot[foot.size/2]
    return listOf(.94,.72,.40,.14).mapIndexed { index, fraction ->
        val row = (top+span*fraction).roundToInt()
        val y = rows.keys.minBy { abs(it-row) }
        val xs = rows.getValue(y)
        val median = xs[xs.size/2]
        val x = if (index < 2) {
            val center = if (index==0) axis else (3*axis+median)/4
            xs.minBy { abs(it-center) }.also { axis=it }
        } else median
        listOf((x+.5)/w,(y+.5)/h)
    }
}
