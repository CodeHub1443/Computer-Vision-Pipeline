#include <iostream>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
}

int main() {
  const char *url = "rtsp://admin:admin123@175.29.168.110:6222/cam/"
                    "realmonitor?channel=30&subtype=0";

  avformat_network_init();

  AVFormatContext *fmt_ctx = nullptr;
  AVDictionary *opts = nullptr;
  av_dict_set(&opts, "rtsp_transport", "tcp", 0);
  av_dict_set(&opts, "rtsp_flags", "prefer_tcp", 0);
  av_dict_set(&opts, "max_delay", "500000", 0);
  av_dict_set(&opts, "stimeout", "10000000", 0); // 10 sec
  av_dict_set(&opts, "buffer_size", "1048576", 0);
  int ret = avformat_open_input(&fmt_ctx, url, nullptr, &opts);
  if (ret < 0) {
    char errbuf[256];
    av_strerror(ret, errbuf, sizeof(errbuf));
    std::cerr << "Failed to open stream: " << errbuf << "\n";
    return -1;
  }

  avformat_find_stream_info(fmt_ctx, nullptr);

  int video_stream_index = -1;
  for (unsigned i = 0; i < fmt_ctx->nb_streams; i++) {
    if (fmt_ctx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
      video_stream_index = i;
      break;
    }
  }

  const AVCodec *decoder = avcodec_find_decoder(AV_CODEC_ID_HEVC);
  AVCodecContext *codec_ctx = avcodec_alloc_context3(decoder);
  avcodec_parameters_to_context(codec_ctx,
                                fmt_ctx->streams[video_stream_index]->codecpar);

  // 🔥 Enable CUDA
  AVBufferRef *hw_device_ctx = nullptr;
  av_hwdevice_ctx_create(&hw_device_ctx, AV_HWDEVICE_TYPE_CUDA, nullptr,
                         nullptr, 0);
  codec_ctx->hw_device_ctx = av_buffer_ref(hw_device_ctx);

  avcodec_open2(codec_ctx, decoder, nullptr);

  AVPacket *pkt = av_packet_alloc();
  AVFrame *frame = av_frame_alloc();

  while (av_read_frame(fmt_ctx, pkt) >= 0) {
    if (pkt->stream_index == video_stream_index) {
      avcodec_send_packet(codec_ctx, pkt);

      while (avcodec_receive_frame(codec_ctx, frame) == 0) {
        if (frame->format == AV_PIX_FMT_CUDA) {
          std::cout << "GPU frame received (CUDA)\n";
        } else {
          std::cout << "CPU frame received\n";
        }
      }
    }
    av_packet_unref(pkt);
  }

  return 0;
}
