#include "yolo.h"
using namespace std;


float sigmoid(float x) { 
    return 1.0 / (1.0 + expf(-x)); 
}


namespace {
const static std::vector<std::string> yolov5Label = { "person", "car", "Boat" };


// 1 head
const uint32_t g_modelOutputBoxNum = 80640;    //20160   80640
const uint32_t g_all = 7;    // 5(box coords + conf) + 2 classes
const double g_NMSThreshold = 0.45;
const double g_scoreThreshold = 0.25;


// 3head
const std::vector<std::vector<int>> m_anchors = {{10, 13, 16, 30, 33, 23}, {30, 61, 62 ,45, 59, 119}, {116, 90, 156, 198, 373, 326}}; // v5 anchor
const int obj_class_num = 2;
const int cell_size = 7;
const std::vector<int> stride = {8, 16, 32};


 const vector<cv::Scalar> g_colors {
        cv::Scalar(0, 0, 255), cv::Scalar(255, 0, 0), cv::Scalar(0, 125, 255)};
}


yolo::yolo(const char* modelPath, uint32_t modelWidth,
                           uint32_t modelHeight)
    :g_modelWidth_(modelWidth), g_modelHeight_(modelHeight)
{
    g_modelPath_ = modelPath;
    out_dims = (aclmdlIODims*)malloc(sizeof(aclmdlIODims));
    in_dims = (aclmdlIODims*)malloc(sizeof(aclmdlIODims));
}

yolo::~yolo()
{
    if (out_dims) {
        free(out_dims);
        out_dims = nullptr;
    }

    if (in_dims) {
        free(in_dims);
        in_dims = nullptr;
    }
}


Result yolo::Init() {

    Yolo_Instant = new basic(g_modelPath_);

    Result ret = Yolo_Instant->Init_atlas();

    ret = Yolo_Instant->CreateInput();
    ret = Yolo_Instant->CreateOutput();

    ret = Yolo_Instant->GetInputShape(in_dims);
    ret = Yolo_Instant->GetOutputShape(out_dims);

    if (Yolo_Instant->DynamicEnabled) {
        ret = Yolo_Instant->SetDynamicHWSize(g_modelHeight_, g_modelWidth_);
        ret = Yolo_Instant->GetInputDynamicShape(in_dims);
    }

    // ret = Yolo_Instant->GetInputShape(in_dims, 0);  // 获取维度信息
    // for (size_t j = 0; j < in_dims->dimCount; j++) {
    //     std::cout << in_dims->dims[j];
    //     if (j < in_dims->dimCount - 1) {
    //         std::cout << "x";
    //     }
    // }
    // std::cout << std::endl;

    
 
    return SUCCESS;
}

Result yolo::UnInit() {
    Yolo_Instant->DestroyResource();
}


Result yolo::Preprocess(cv::Mat resize_img) {
    struct  timeval tstart,tend, tmid;
    double timeuse;

    gettimeofday(&tstart,NULL);

    printf("xxxxxxxxx %d , %d\n", resize_img.rows, resize_img.cols);
    // NV12格式: resize_img.rows = 真实高度 * 1.5，需要除以1.5得到真实图像尺寸
    const float imageInfo[4] = {(float)resize_img.rows / 1.5f, (float)resize_img.cols,
                                (float)resize_img.rows / 1.5f, (float)resize_img.cols};

    int ret = 0;
    // DynamicEnabled: SetDynamicHWSize 在 Init() 中已调用
    // imageInfo 是 NMS 算子的输入，不是动态分辨率的输入
    // inputSize==2 + DynamicEnabled: 动态分辨率+无NMS，只传图像
    // inputSize==2 + !DynamicEnabled: NMS+无动态分辨率，传图像+imageInfo
    // inputSize==3: 动态分辨率+NMS，传图像+imageInfo
    if (Yolo_Instant->inputSize == 1) {
        ret = Yolo_Instant->SetProcessInputItem(static_cast<void*>(resize_img.data), 0);
    } else if (Yolo_Instant->inputSize == 2 && Yolo_Instant->DynamicEnabled) {
        ret = Yolo_Instant->SetProcessInputItem(static_cast<void*>(resize_img.data), 0);
    } else if (Yolo_Instant->inputSize >= 2) {
        ret = Yolo_Instant->SetProcessInputItem(static_cast<void*>(resize_img.data), 0);
        ret = Yolo_Instant->SetProcessInputItem((void*)imageInfo, 1);
    }

    gettimeofday(&tend,NULL);
    timeuse = 1000000*(tend.tv_sec - tstart.tv_sec) + \
				(tend.tv_usec - tstart.tv_usec);
    std::cout<<"preprocess time:  "<< timeuse/1000<<"ms"<<std::endl;

    return SUCCESS;
}




Result yolo::Inference() {
    
    struct  timeval tstart,tend;
    double timeuse;
    gettimeofday(&tstart,NULL);

    Result ret = Yolo_Instant->inference();

    gettimeofday(&tend,NULL);
    timeuse = 1000000*(tend.tv_sec - tstart.tv_sec) + \
				(tend.tv_usec - tstart.tv_usec);
    std::cout<<"Inference   time:  "<< timeuse/1000<<"ms"<<std::endl;

    return SUCCESS;
}




vector<BBox> yolo::Postprocess_1head() {
    struct  timeval tstart,tend,tbuffer;
    double timeuse;
    gettimeofday(&tstart,NULL);

    // uint32_t dataSize = 0;
    float* detectData = (float *)Yolo_Instant->GetInferenceOutputItem(0);    

    // if (detectData == nullptr) return FAILED;
    vector <BBox> boxes;

    gettimeofday(&tbuffer,NULL);

    timeuse = 1000000*(tbuffer.tv_sec - tstart.tv_sec) + \
	                      (tbuffer.tv_usec - tstart.tv_usec);
    // std::cout<<"Buffer time: " <<timeuse/1000<<std::endl;

  
    for (uint32_t i = 0; i < g_modelOutputBoxNum; i++) {
        float maxValue = 0;
        float maxIndex = 0;
        float cf = detectData[4 + i * g_all];
        if(cf >= g_scoreThreshold)
        {
            float x = detectData[0 + i * g_all];
            float y = detectData[1 + i * g_all];
            float w = detectData[2 + i * g_all];
            float h = detectData[3 + i * g_all];

            for (uint32_t j = 5; j < g_all; ++j) {
                float value = detectData[i * g_all + j];
                if (value > maxValue) {
                    maxIndex = j - 5;
                    maxValue = value;
                }
            }
            //cout << "--------------- --第" << i << "轮类别筛选结束----------" << endl;
            if (cf * maxValue >= g_scoreThreshold) {
                BBox b;
                b.x = x;
                b.y = y;
                b.w = w;
                b.h = h;
                b.score = cf;
                b.classIndex = maxIndex;
                b.index = i;
                
                boxes.push_back(b);
            }
        }
    }

    vector <BBox> result;
    NMS(boxes, result);

    std::cout << "===== Postprocess_1head all boxes =====" << std::endl;
    for (size_t i = 0; i < result.size(); ++i) {
        printf("box%zu: x=%.2f y=%.2f w=%.2f h=%.2f score=%.2f class=%d\n",
               i, result[i].x, result[i].y, result[i].w, result[i].h,
               result[i].score, result[i].classIndex);
    }
    std::cout << "Total boxes: " << result.size() << std::endl;

    gettimeofday(&tend,NULL);
    timeuse = 1000000*(tend.tv_sec - tstart.tv_sec) + \
		           (tend.tv_usec - tstart.tv_usec);
    std::cout<<"Postprocess time:  "<<timeuse/1000<<"ms"<<std::endl;
    if (Yolo_Instant->g_runMode_ == ACL_HOST) {
	aclError ret = aclrtFreeHost(detectData);
        //delete[]((uint8_t *)detectData);
        //delete[]((uint8_t*)boxNum);
    }
    // std::cout<<result.size()<<std::endl;
    return result;
}


vector<BBox> yolo::Postprocess_3head()
{
    struct  timeval tstart,tend,tbuffer1, tbuffer2;
    double timeuse, timeuse1;
    gettimeofday(&tstart,NULL);

    vector<BBox> boxes;

    int ret = Yolo_Instant->GetOutputShape(out_dims);
    for(int n = 0; n < Yolo_Instant->outputSize; n++)//Yolo_Instant->outputSize
    {   
        // n = 0;
        // std::cout<<"步长为："<<stride[n]<<std::endl;

        int grid_h = g_modelHeight_ / stride[n];
        int grid_w = g_modelWidth_ / stride[n];
        // std::cout<<"grid_w = "<<grid_w<<", "<<"grid_h = "<<grid_h<<std::endl;
        int grid_len = grid_w * grid_h;

        gettimeofday(&tbuffer1,NULL);
        float* input = (float *)Yolo_Instant->GetInferenceOutputItem(n);    // 1x(n+5)x3 x80x80
        gettimeofday(&tbuffer2,NULL);

        timeuse1 = 1000000*(tbuffer2.tv_sec - tbuffer1.tv_sec) + (tbuffer2.tv_usec - tbuffer1.tv_usec);
        // std::cout<<"Buffer time: " <<timeuse1/1000<<std::endl;
        
        std::vector<int> anchor = m_anchors.at(n);
        for(int a = 0; a < 3; a++){
            // std::cout<<"anchor = "<<anchor[a * 2]<<" "<<anchor[a * 2 +1]<<std::endl;
            for(int i = 0; i < grid_h; i++){
                for(int j = 0; j < grid_w; j++){
                    float box_conf = sigmoid(input[(cell_size * a + 4) * grid_len + i * grid_w + j]);
                    // float box_conf = sigmoid(input[(a *  + 4) * grid_len + i * grid_w + j]);
                    if(box_conf > g_scoreThreshold){       // 初筛
                        int     offset = (cell_size* a) * grid_len + i * grid_w + j;
                        float* in_ptr = input + offset;
                        float   box_x  = 2 * sigmoid(*in_ptr) - 0.5;
                        float   box_y  = 2 * sigmoid(in_ptr[1 * grid_len]) - 0.5;
                        float   box_w  = sigmoid(in_ptr[2 * grid_len]);
                        float   box_h  = sigmoid(in_ptr[3 * grid_len]);
                        box_x          = (box_x + j) * (float)stride[n];
                        box_y          = (box_y + i) * (float)stride[n];
                        box_w          = 4 * box_w * box_w * (float)anchor[a * 2];     //n*6为vector索引
                        box_h          = 4 * box_h * box_h * (float)anchor[a * 2 + 1];
                        
                        float maxClassProbs = in_ptr[5 * grid_len];
                        int   maxClassId    = 0;
                        for (int k = 0; k < obj_class_num; ++k) {
                            float prob = in_ptr[(5 + k) * grid_len];
                            if (prob > maxClassProbs) {
                                maxClassId    = k;
                                maxClassProbs = prob;
                            }
                        }
        
                        float prob_t = box_conf * sigmoid(maxClassProbs);
                        if(prob_t > g_scoreThreshold){       // 细筛
                            BBox b;
                            b.x = box_x;
                            b.y = box_y;
                            b.w = box_w;
                            b.h = box_h;
                            b.score = box_conf;
                            b.classIndex = maxClassId;
                            boxes.push_back(b);
                        }
                    }
                }
            }
        }

        if (Yolo_Instant->g_runMode_ == ACL_HOST) {
	        aclError ret = aclrtFreeHost(input);
        } 
    }   
       
    vector<BBox> result;
    NMS(boxes, result);

    gettimeofday(&tend,NULL);
    timeuse = 1000000*(tend.tv_sec - tstart.tv_sec) + (tend.tv_usec - tstart.tv_usec);
    std::cout<<"Postprocess time: "<<timeuse/1000<<std::endl;
    std::cout<<"检测个数: "<<result.size()<<std::endl;
    return result;
}

vector<BBox> yolo::Postprocess_nms()
{
    struct  timeval tstart,tend;
    double timeuse;
    gettimeofday(&tstart,NULL);

    float* databuffer = (float *)Yolo_Instant->GetInferenceOutputItem(0);
    uint32_t totalBox = ((uint32_t *)Yolo_Instant->GetInferenceOutputItem(1))[0];

    vector<BBox> boxes;
    uint32_t wstride = totalBox;
    for (uint32_t i = 0; i < totalBox; i++) {
        float score = databuffer[wstride * 4 + i];
        if (score < g_scoreThreshold) {
            continue;
        }

        BBox b;
        float x1 = databuffer[wstride * 0 + i];
        float y1 = databuffer[wstride * 1 + i];
        float x2 = databuffer[wstride * 2 + i];
        float y2 = databuffer[wstride * 3 + i];

        b.score = score;
        b.classIndex = (int)databuffer[wstride * 5 + i];
        b.x = (x1 + x2) / 2;
        b.y = (y1 + y2) / 2;
        b.w = x2 - x1;
        b.h = y2 - y1;


        boxes.push_back(b);
    }

    vector<BBox> result;
    NMS(boxes, result);


    gettimeofday(&tend,NULL);
    timeuse = 1000000*(tend.tv_sec - tstart.tv_sec) + (tend.tv_usec - tstart.tv_usec);
    std::cout<<"Postprocess time(nms): "<<timeuse/1000<<std::endl;

    return result;
}

void yolo::NMS(vector<BBox> &boxes, vector<BBox> &result)
{
    result.clear();
    sort(boxes.begin(), boxes.end(), SortScore);  //按照置信度从大到小排序

    while (boxes.size() != 0) {
        result.push_back(boxes[0]);
        size_t index = 1;
        while (boxes.size() > index) {
            float iou = IOU(boxes[0], boxes[index]);
            if (iou > g_NMSThreshold) {
                boxes.erase(boxes.begin() + index);
                continue;
            }
            ++index;
            //cout<<index<<endl;
        }
        boxes.erase(boxes.begin());
    }
}

float yolo::IOU(const BBox &b1, const BBox &b2)
{
    float x1 = max(b1.x - b1.w / 2, b2.x - b2.w / 2);
    float y1 = max(b1.y - b1.h / 2, b2.y - b2.h / 2);
    float x2 = min(b1.x + b1.w / 2, b2.x + b2.w / 2);
    float y2 = min(b1.y + b1.h / 2, b2.y + b2.h / 2);
    float w = max(0.0f, x2 - x1 + 1);
    float h = max(0.0f, y2 - y1 + 1);
    float area = w * h;
    return area / (b1.w * b1.h + b2.w * b2.h - area);
}

bool yolo::SortScore(BBox box1, BBox box2)
{
    return box1.score > box2.score;
}

void yolo::DrawBoundBoxToImage(vector<BBox>& detectionResults, cv::Mat image)
{
    int half = 2;
    float w = float(image.cols) / float(g_modelWidth_);
    float h = float(image.rows) / float(g_modelHeight_);
    for (int i = 0; i < detectionResults.size(); ++i) {
        cv::Point p1, p2;
        p1.x = (uint32_t)((detectionResults[i].x - detectionResults[i].w / half) * w);
        p1.y = (uint32_t)((detectionResults[i].y - detectionResults[i].h / half) * h);
        p2.x = (uint32_t)((detectionResults[i].x + detectionResults[i].w / half) * w);
        p2.y = (uint32_t)((detectionResults[i].y + detectionResults[i].h / half) * h);
        cv::rectangle(image, p1, p2, g_colors[detectionResults[i].classIndex], 2);
        char name[50];
        sprintf(name, "%.1d_%.3f", detectionResults[i].classIndex, detectionResults[i].score);
        // 图片，添加的文字，左上角坐标，字体，字体大小，颜色，字体粗细
        cv::putText(image, name, p1, cv::FONT_HERSHEY_SIMPLEX, 1, g_colors[detectionResults[i].classIndex], 1);
	}

    // cv::imshow("output_pic", image);
    cv::imwrite("./output_pic.jpg", image);
}
