#pragma once
#include "index.h"
#include "hnswlib.h"
#include "onnxruntime_cxx_api.h"
#include <memory>

struct Neural {
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "search"};
    Ort::SessionOptions options;
    Ort::MemoryInfo cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    unique_ptr<Ort::Session> encoder, ranker;
    unordered_map<string, int> vocab;

    Neural(bool dense, bool rank) {
        options.SetIntraOpNumThreads(1);
        if (dense) {
            encoder = make_unique<Ort::Session>(env, L"run/encoder.onnx", options);
            ifstream file("run/vocab.txt");
            string word;
            int i = 0;
            while (getline(file, word)) vocab[word] = i++;
        }
        if (rank) ranker = make_unique<Ort::Session>(env, L"run/ranker.onnx", options);
    }

    vector<int64_t> pieces(const vector<string>& words) const {
        vector<int64_t> ids{101};
        for (const string& word : words) {
            size_t start = 0, old = ids.size();
            while (start < word.size()) {
                size_t end = word.size();
                while (end > start) {
                    string piece = (start ? "##" : "") + word.substr(start, end-start);
                    auto it = vocab.find(piece);
                    if (it != vocab.end()) {
                        ids.push_back(it->second);
                        break;
                    }
                    end--;
                }
                if (end == start) {
                    ids.resize(old);
                    ids.push_back(100);
                    break;
                }
                start = end;
            }
        }
        if (ids.size() > 255) ids.resize(255);
        ids.push_back(102);
        return ids;
    }

    array<float,384> embed(vector<int64_t>& ids) {
        vector<int64_t> mask(ids.size(), 1);
        int64_t shape[] = {1, int64_t(ids.size())};
        Ort::Value inputs[] = {
            Ort::Value::CreateTensor<int64_t>(cpu, ids.data(), ids.size(), shape, 2),
            Ort::Value::CreateTensor<int64_t>(cpu, mask.data(), mask.size(), shape, 2)
        };
        const char* names[] = {"ids", "mask"};
        const char* output[] = {"embedding"};
        auto result = encoder->Run(Ort::RunOptions{nullptr}, names, inputs, 2, output, 1);
        array<float,384> v;
        copy_n(result[0].GetTensorData<float>(), 384, v.begin());
        return v;
    }

    vector<float> predict(float* x, int n) {
        int64_t shape[] = {n, 19};
        auto input = Ort::Value::CreateTensor<float>(cpu, x, 19*n, shape, 2);
        const char* names[] = {"features"};
        auto name = ranker->GetOutputNameAllocated(0, Ort::AllocatorWithDefaultOptions());
        const char* out[] = {name.get()};
        auto result = ranker->Run(Ort::RunOptions{nullptr}, names, &input, 1, out, 1);
        auto p = result[0].GetTensorData<float>();
        return {p, p+n};
    }
};

void makeGraph(int n) {
    hnswlib::InnerProductSpace space(384);
    hnswlib::HierarchicalNSW<float> graph(&space, n, 16, 150);
    ifstream in("run/vectors.bin", ios::binary);
    array<float,384> v;
    for (int i = 0; i < n; i++) {
        if (!in.read((char*)v.data(), sizeof(v))) throw runtime_error("Missing vectors");
        graph.addPoint(v.data(), i);
    }
    graph.saveIndex("run/graph.bin");
}
