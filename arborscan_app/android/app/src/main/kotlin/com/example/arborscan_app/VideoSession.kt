package com.example.arborscan_app

import android.app.Activity
import android.content.Intent
import android.os.Handler
import android.os.Looper
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.util.concurrent.CancellationException
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/** Single private session. File paths and media never leave the device. */
class VideoSession(private val activity: Activity, messenger: BinaryMessenger) {
    private val channel = MethodChannel(messenger,"arborscan/tree_motion")
    private val main = Handler(Looper.getMainLooper())
    private val executor = Executors.newSingleThreadExecutor()
    private val cancelled = AtomicBoolean()
    private var closed = false
    private var busy = false
    private var pending: MethodChannel.Result? = null
    private val root = File(activity.cacheDir,"tree-motion-v1")
    private var session: VideoFrames? = null

    init {
        val stale = root.listFiles()?.toList().orEmpty()
        executor.execute { stale.forEach { it.deleteRecursively() } }
        channel.setMethodCallHandler { call,result ->
            when {
                call.method=="cancel" -> {
                    cancelled.set(true)
                    result.success(null)
                }
                busy || pending!=null -> result.error("busy","Дождитесь окончания операции.",null)
                call.method=="choose" -> {
                    pending=result
                    try {
                        val files=Intent(Intent.ACTION_OPEN_DOCUMENT)
                            .addCategory(Intent.CATEGORY_OPENABLE).setType("video/*")
                        if (android.os.Build.VERSION.SDK_INT>=33) {
                            try {
                                activity.startActivityForResult(Intent(android.provider.MediaStore.ACTION_PICK_IMAGES)
                                    .setType("video/*"),1003)
                            } catch (_: android.content.ActivityNotFoundException) {
                                activity.startActivityForResult(files,1003)
                            }
                        } else activity.startActivityForResult(files,1003)
                    } catch (_: Exception) {
                        pending=null
                        result.error("picker","Не удалось открыть выбор видео.",null)
                    }
                }
                call.method=="track" -> run(result) { progress ->
                    val current=session ?: error("cache")
                    current.track(call.arguments as Map<*,*>,progress)
                }
                call.method=="clear" -> {
                    val current=session
                    session=null
                    executor.execute { current?.folder?.deleteRecursively() }
                    result.success(null)
                }
                else -> result.notImplemented()
            }
        }
    }

    private fun run(result: MethodChannel.Result, job: ((Int)->Unit)->Any) {
        busy=true
        cancelled.set(false)
        executor.execute {
            var last = -2
            val progress: (Int)->Unit = { value ->
                if (cancelled.get()) throw CancellationException()
                if (value!=last) {
                    last=value
                    main.post { if (!closed) channel.invokeMethod("progress",value) }
                }
            }
            try {
                val data=job(progress)
                main.post { busy=false; if (!closed) result.success(data) }
            } catch (e: Exception) {
                val message=when(e.message) {
                    "duration" -> "Выберите видео продолжительностью до 3 минут."
                    "space" -> "Мало места для кадров. Выберите более короткое видео."
                    "short" -> "Для отслеживания нужно хотя бы два кадра."
                    "cache" -> "Кадры удалены из кэша. Откройте видео заново."
                    else -> "Не удалось прочитать видео. Попробуйте MP4 с кодеком H.264."
                }
                main.post {
                    busy=false
                    if (!closed) {
                        if (e is CancellationException) result.success(null)
                        else result.error("video",message,null)
                    }
                }
            }
        }
    }

    fun onResult(code: Int,status: Int,intent: Intent?): Boolean {
        if (code!=1003) return false
        val callback=pending ?: return true
        pending=null
        val uri=intent?.data
        if (status!=Activity.RESULT_OK || uri==null) callback.success(null)
        else if (uri.scheme!="content") callback.error("video","Выберите файл через системное меню.",null)
        else run(callback) { progress ->
            root.mkdirs()
            val clip=VideoFrames(File(root,java.util.UUID.randomUUID().toString()).apply { check(mkdir()) })
            try {
                val data=clip.read(activity,uri,progress)
                progress(100)
                session?.folder?.deleteRecursively()
                session=clip
                data
            } catch (e: Exception) {
                clip.folder.deleteRecursively()
                throw e
            }
        }
        return true
    }

    fun close() {
        closed=true
        cancelled.set(true)
        channel.setMethodCallHandler(null)
        executor.execute { session?.folder?.deleteRecursively() }
        executor.shutdown()
    }
}
