#pragma once
#include <iostream>
#include "acl/acl.h"
#include "type_api.h"

using namespace std;

class basic
{
private:
    /* data */
    uint32_t g_modelId_;
    int32_t g_deviceId_;  // Device ID, default is 0

    
    aclmdlDesc *g_modelDesc_;
    aclrtContext g_context_;
    aclrtStream g_stream_;
    aclmdlDataset *g_input_;
    aclmdlDataset *g_output_;

    
    
    const char* omModelPath;

public:
    basic(const char* modelPath);
    ~basic();
    
    bool DynamicEnabled = false;
    size_t m_dynamic_tensor_idx = 0;

    aclrtRunMode g_runMode_;

    size_t inputSize;
    size_t outputSize;
  
public:
    Result Init_atlas();

    Result CreateInput();
    Result CreateOutput();

    Result SetDynamicHWSize(uint64_t height, uint64_t width);

    Result inference();

    Result SetProcessInputItem(void* data, uint32_t idx);

    void* GetInferenceOutputItem(uint32_t idx);

    void* CopyDataDeviceToLocal(void* deviceData, uint32_t dataSize);

    Result GetOutputShape(aclmdlIODims* out_dims);
    Result GetInputShape(aclmdlIODims* in_dims);
    Result GetInputDynamicShape(aclmdlIODims* in_dims);

    void DestroyResource();
    void DestroyDesc();
    void DestroyInput();
    void DestroyOutput();
};

