package com.example.arborscan_app

import android.content.Context
import android.graphics.Bitmap
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import java.io.File
import kotlin.math.*

/** Decode in presentation order. Keep sampled display frames, not audio or the full movie. */
class VideoFrames(val folder: File) {
    val times = mutableListOf<Long>()
    var width = 0
    var height = 0
    var trees = emptyList<Map<String, Any>>()
    var modelError = false

    private fun preview(image: Image, rotation: Int): Bitmap {
        val crop = image.cropRect
        val scale = min(1.0,640.0/max(crop.width(),crop.height()))
        val w = (crop.width()*scale).roundToInt()
        val h = (crop.height()*scale).roundToInt()
        require(min(w,h)>=48)
        width = if (rotation%180==0) w else h
        height = if (rotation%180==0) h else w
        val planes = image.planes
        val (yp,up,vp) = planes
        val yy = yp.buffer
        val uu = up.buffer
        val vv = vp.buffer
        val ys = yp.pixelStride
        val us = up.pixelStride
        val vs = vp.pixelStride
        val colors = IntArray(w*h)
        for (j in 0 until h) {
            val row = crop.top+j*crop.height()/h
            val yRow = yy.position()+row*yp.rowStride
            val uRow = uu.position()+row/2*up.rowStride
            val vRow = vv.position()+row/2*vp.rowStride
            for (i in 0 until w) {
                val col = crop.left+i*crop.width()/w
                val y = 298*((yy.get(yRow+col*ys).toInt() and 255)-16)+128
                val u = (uu.get(uRow+col/2*us).toInt() and 255)-128
                val v = (vv.get(vRow+col/2*vs).toInt() and 255)-128
                val red = ((y+409*v) shr 8).coerceIn(0,255)
                val green = ((y-100*u-208*v) shr 8).coerceIn(0,255)
                val blue = ((y+516*u) shr 8).coerceIn(0,255)
                val dst = when(rotation) {
                    90 -> i*h+h-1-j
                    180 -> w*h-1-j*w-i
                    270 -> (w-1-i)*h+j
                    else -> j*w+i
                }
                colors[dst] = -0x1000000 or (red shl 16) or (green shl 8) or blue
            }
        }
        return Bitmap.createBitmap(colors,width,height,Bitmap.Config.ARGB_8888)
    }

    fun read(context: Context, uri: Uri, progress: (Int) -> Unit): Map<String,Any> {
        val source = MediaExtractor()
        try {
            source.setDataSource(context,uri,null)
            val index = (0 until source.trackCount).firstOrNull {
                source.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("video/")==true
            } ?: error("No video track")
            source.selectTrack(index)
            val f = source.getTrackFormat(index)
            val duration = if (f.containsKey(MediaFormat.KEY_DURATION)) f.getLong(MediaFormat.KEY_DURATION) else 0L
            check(duration<=180_000_000L) { "duration" }
            val angle = if (f.containsKey(MediaFormat.KEY_ROTATION)) f.getInteger(MediaFormat.KEY_ROTATION) else 0
            require(angle in listOf(0,90,180,270))
            f.setInteger(MediaFormat.KEY_ROTATION,0)
            f.setInteger(MediaFormat.KEY_COLOR_FORMAT,MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
            val decoder = MediaCodec.createDecoderByType(f.getString(MediaFormat.KEY_MIME)!!)
            try {
                decoder.configure(f,null,null,0)
                decoder.start()
                val info = MediaCodec.BufferInfo()
                var inputDone = false
                var start = -1L
                var next = 0L
                var idle = 0
                var bytes = 0L
                while (true) {
                    progress(if(duration>0) min(99,(100*next/duration).toInt()) else -1)
                    if (!inputDone) {
                        val input = decoder.dequeueInputBuffer(5000)
                        if (input>=0) {
                            val buffer = decoder.getInputBuffer(input)!!
                            val size = source.readSampleData(buffer,0)
                            if (size<0) {
                                decoder.queueInputBuffer(input,0,0,0,MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                inputDone = true
                            } else {
                                decoder.queueInputBuffer(input,0,size,source.sampleTime,0)
                                source.advance()
                            }
                            idle = 0
                        }
                    }
                    val output = decoder.dequeueOutputBuffer(info,5000)
                    if (output < 0) {
                        check(++idle < 2000)
                        continue
                    }
                    idle=0
                    try {
                        if (info.size>0 && info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG==0) {
                            if (start<0) start=info.presentationTimeUs
                            val elapsed=info.presentationTimeUs-start
                            check(elapsed<=180_000_000L) { "duration" }
                            if (elapsed>=next) {
                                val bitmap=decoder.getOutputImage(output)!!.use { preview(it,angle) }
                                try {
                                    if (times.isEmpty()) {
                                        try { trees=VideoTreeModel.detect(context,bitmap) }
                                        catch (_: Exception) { modelError=true }
                                        catch (_: LinkageError) { modelError=true }
                                    }
                                    val file=File(folder,"${times.size}.jpg")
                                    check(folder.usableSpace>32L*1024*1024) { "space" }
                                    file.outputStream().use { check(bitmap.compress(Bitmap.CompressFormat.JPEG,90,it)) }
                                    bytes+=file.length()
                                    check(bytes<=160L*1024*1024) { "space" }
                                    times.add(elapsed)
                                    next=(elapsed/125000+1)*125000
                                } finally { bitmap.recycle() }
                            }
                        }
                    } finally { decoder.releaseOutputBuffer(output,false) }
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM!=0) break
                }
            } finally { decoder.release() }
        } finally { source.release() }
        check(times.size>=2) { "short" }
        return mapOf("folder" to folder.path, "times" to times, "width" to width,
            "height" to height, "trees" to trees, "modelError" to modelError)
    }

    fun track(edits: Map<*,*>, progress: (Int)->Unit): List<List<List<Double>?>> {
        val trackers=List(4) { SwayTracker(width,height) }
        val gray=IntArray(width*height)
        return times.indices.map { index ->
            progress(100*index/times.size)
            val bitmap=android.graphics.BitmapFactory.decodeFile(File(folder,"$index.jpg").path)
                ?: error("cache")
            try {
                check(bitmap.width==width && bitmap.height==height)
                bitmap.getPixels(gray,0,width,0,0,width,height)
            } finally { bitmap.recycle() }
            for (i in gray.indices) {
                val c=gray[i]
                gray[i]=((c shr 16 and 255)*77+(c shr 8 and 255)*150+(c and 255)*29) shr 8
            }
            val row=edits[index.toString()] as? Map<*,*>
            trackers.mapIndexed { id,tracker ->
                val xy=row?.get(id.toString()) as? List<*>
                val point=xy?.let { SwayPoint((it[0] as Number).toDouble(),(it[1] as Number).toDouble()) }
                tracker.next(gray,point)?.values()
            }
        }
    }
}
