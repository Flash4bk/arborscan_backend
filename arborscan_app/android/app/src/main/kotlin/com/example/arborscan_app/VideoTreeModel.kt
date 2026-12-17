package com.example.arborscan_app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import org.tensorflow.lite.Interpreter
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.*

/** Decode both outputs of the bundled one-class YOLO segmentation network. */
object VideoTreeModel {
    private const val N = 8400
    private const val S = 640
    private const val M = 160
    private data class Box(val rect: RectF, val index: Int, val score: Float)

    fun detect(context: Context, image: Bitmap): List<Map<String, Any>> {
        val bytes = context.assets.open("best_float16.tflite").use { it.readBytes() }
        fun buffer(size: Int) = ByteBuffer.allocateDirect(size).order(ByteOrder.nativeOrder())
        val model = buffer(bytes.size).apply { put(bytes); rewind() }
        val scale = S.toFloat()/max(image.width,image.height)
        val w = image.width*scale
        val h = image.height*scale
        val x0 = (S-w)/2
        val y0 = (S-h)/2
        val square = Bitmap.createBitmap(S,S,Bitmap.Config.ARGB_8888)
        Canvas(square).apply {
            drawColor(0xff727272.toInt())
            drawBitmap(image,null,RectF(x0,y0,x0+w,y0+h),Paint(Paint.FILTER_BITMAP_FLAG))
        }
        val pixels = IntArray(S*S)
        square.getPixels(pixels,0,S,0,0,S,S)
        square.recycle()
        val input = buffer(12*S*S)
        for (c in pixels) {
            input.putFloat((c shr 16 and 255)/255f)
            input.putFloat((c shr 8 and 255)/255f)
            input.putFloat((c and 255)/255f)
        }
        input.rewind()
        val output = buffer(4*37*N)
        val proto = buffer(4*M*M*32)
        Interpreter(model, Interpreter.Options().setNumThreads(2)).use { net ->
            require(net.getOutputTensor(0).shape().contentEquals(intArrayOf(1,37,N)))
            require(net.getOutputTensor(1).shape().contentEquals(intArrayOf(1,M,M,32)))
            net.runForMultipleInputsOutputs(arrayOf(input),mapOf(0 to output,1 to proto))
        }
        fun value(channel: Int,i: Int) = output.getFloat(4*(channel*N+i))
        val candidates = ArrayList<Box>()
        for (i in 0 until N) {
            val score = value(4,i)
            if (!score.isFinite() || score < 0.25f) continue
            val cx = value(0,i)*S
            val cy = value(1,i)*S
            val a = value(2,i)*S/2
            val b = value(3,i)*S/2
            val box = RectF(cx-a,cy-b,cx+a,cy+b)
            if (box.intersect(x0,y0,x0+w,y0+h) && box.width()>=w*.035 && box.height()>=h*.12)
                candidates.add(Box(box,i,score))
        }
        val kept = ArrayList<Box>()
        fun area(b: RectF) = b.width()*b.height()
        for (box in candidates.sortedByDescending { it.score }) {
            if (kept.any {
                val r = RectF(it.rect)
                r.intersect(box.rect) && area(r) > .5f*(area(it.rect)+area(box.rect)-area(r))
            }) continue
            kept.add(box)
            if (kept.size==8) break
        }
        return kept.sortedByDescending { it.score*sqrt(area(it.rect)) }.mapNotNull { box ->
            val mw = (w/4).roundToInt()
            val mh = (h/4).roundToInt()
            val mask = IntArray(mw*mh)
            var top = mh
            var bottom = -1
            for (y in 0 until mh) for (x in 0 until mw) {
                val u = x0+4*x+2
                val v = y0+4*y+2
                if (!box.rect.contains(u,v)) continue
                val offset = ((v/4).toInt()*M+(u/4).toInt())*32
                var logit = 0f
                for (j in 0 until 32) logit += value(j+5,box.index)*proto.getFloat(4*(offset+j))
                if (logit > 0) {
                    mask[y*mw+x]=0x7233f7ac
                    top=min(top,y)
                    bottom=max(bottom,y)
                }
            }
            if (bottom-top < 12 || mask.count { it!=0 } < 24) return@mapNotNull null
            val points = treeLandmarks(mask,mw,mh,top,bottom)
            val overlay = Bitmap.createBitmap(mask,mw,mh,Bitmap.Config.ARGB_8888)
            val png = ByteArrayOutputStream().apply { overlay.compress(Bitmap.CompressFormat.PNG,100,this) }
            overlay.recycle()
            mapOf("mask" to png.toByteArray(), "points" to points)
        }
    }
}
