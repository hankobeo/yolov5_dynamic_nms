#include "yolo.h"
#include <thread>

using namespace cv;

void swapYUV_I420toNV12(unsigned char* i420bytes, unsigned char* nv12bytes, int width, int height)
{    
    int nLenY = width * height;    
    int nLenU = nLenY / 4;
    memcpy(nv12bytes, i420bytes, width * height);
    for(int i = 0; i < nLenU; i++){        
        nv12bytes[nLenY + 2 * i] = i420bytes[nLenY + i];              // U        
        nv12bytes[nLenY + 2 * i + 1] = i420bytes[nLenY + nLenU + i];        // V    
    }
}

void BGR2YUV_nv12(cv::Mat src, cv::Mat &dst)
{    
    int w_img = src.cols;    
    int h_img = src.rows;    
    dst = cv::Mat(h_img*1.5, w_img, CV_8UC1, cv::Scalar(0));    
    cv::Mat src_YUV_I420(h_img*1.5, w_img, CV_8UC1, cv::Scalar(0));  //YUV_I420    
    cvtColor(src, src_YUV_I420, COLOR_BGR2YUV_I420);    
    swapYUV_I420toNV12(src_YUV_I420.data, dst.data, w_img, h_img);
}

int main()
{
    uint32_t g_modelWidth = 1920;
    uint32_t g_modelHeight = 1056;
    std::string imgname = "../models/IR.jpg";
    const char* g_modelPath = "../models/yolov5s_ir_1280x1024_2cls_dynamic_nms_YUV420.om";
    

    yolo * detect = new yolo(g_modelPath, g_modelWidth, g_modelHeight);
    Result ret = detect->Init();

    cv::Mat img = cv::imread(imgname);


    cv::Mat resize_img;
    cv::resize(img, resize_img, cv::Size(g_modelWidth, g_modelHeight));
    cv::Mat NV12Mat;
    BGR2YUV_nv12(resize_img, NV12Mat);

    vector<BBox> output;
    
  
    ret = detect->Preprocess(NV12Mat);
    ret = detect->Inference();

    // output = detect->Postprocess_1head();
    // output = detect->Postprocess_3head();
    output = detect->Postprocess_nms();

    printf("output size = %d\n", output.size());

    detect->DrawBoundBoxToImage(output, img);
    output.clear();

    ret = detect->UnInit();

    return 0;
}


