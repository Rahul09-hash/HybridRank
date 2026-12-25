#pragma once
#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <queue>
#include <random>
#include <sstream>
#include <unordered_map>
#include <vector>
#include <span>
using namespace std;
using Byte = unsigned char;
using Hit = pair<double, int>;
using Hits = vector<Hit>;

struct Mapping {
    HANDLE file, mapping;
    const Byte* data;
    Mapping(const char* path) {
        file = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        mapping = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        data = (const Byte*)MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
        if (!data) throw runtime_error(path);
    }
    ~Mapping() {
        UnmapViewOfFile(data);
        CloseHandle(mapping);
        CloseHandle(file);
    }
};

vector<string> tokenize(string text) {
    for (char& c : text) {
        unsigned char ch = c;
        c = ispunct(ch) ? ' ' : tolower(ch);
    }
    istringstream stream(text);
    vector<string> words;
    string word;
    while (stream >> word) words.push_back(word);
    return words;
}

void encode(vector<Byte>& buf, unsigned n) {
    while (n >= 128) {
        buf.push_back((n & 127) | 128);
        n >>= 7;
    }
    buf.push_back(n);
}

unsigned decode(const Byte*& p) {
    unsigned n = 0, shift = 0;
    while (*p >= 128) {
        n |= unsigned(*p++ & 127) << shift;
        shift += 7;
    }
    return n | (unsigned(*p++) << shift);
}

struct Block {
    long long offset;
    double bound;
    int last, count;
};
struct Term {
    double idf;
    vector<Block> blocks;
};

double bm25(double idf, int tf, int length, double avg, double k1, double b) {
    return idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg));
}

void build(double k1, double b) {
    ifstream docs("run/docs.tsv");
    ofstream meta("run/meta.txt"), tokens("run/tokens.bin", ios::binary);
    ofstream index("run/postings.bin", ios::binary), dict("run/dict.txt");
    unordered_map<string, int> ids;
    vector<vector<pair<int,int>>> lists;
    vector<int> lengths;
    long long total = 0;
    string line;
    while (getline(docs, line)) {
        auto tab = line.find('\t');
        int d = lengths.size();
        auto words = tokenize(line.substr(tab+1));
        meta << line.substr(0, tab) << " " << words.size() << "\n";
        lengths.push_back(words.size());
        total += words.size();
        for (auto& word : words) {
            int id = ids.emplace(word, ids.size()).first->second;
            if (id == int(lists.size())) lists.emplace_back();
            tokens.write((char*)&id, 4);
            auto& list = lists[id];
            if (list.empty() || list.back().first != d) list.emplace_back(d, 0);
            list.back().second++;
        }
    }
    if (!total) throw runtime_error("Empty corpus");
    double avg = double(total) / lengths.size();
    dict.precision(17);
    dict << avg << " " << k1 << " " << b << " " << ids.size() << "\n";
    for (auto& [word, id] : ids) {
        auto& list = lists[id];
        double idf = log((lengths.size() + 1.) / (list.size() + .5));
        dict << word << " " << id << " " << idf << " " << (list.size()+127)/128 << "\n";
        for (size_t start = 0; start < list.size(); start += 128) {
            int count = min<size_t>(128, list.size()-start);
            vector<Byte> buf;
            int last = 0;
            double bound = 0;
            for (int i = 0; i < count; i++) {
                auto [d, tf] = list[start+i];
                encode(buf, d-last);
                encode(buf, tf);
                last = d;
                bound = max(bound, bm25(idf, tf, lengths[d], avg, k1, b));
            }
            const Byte* p = buf.data();
            int doc = 0;
            for (int i = 0; i < count; i++) {
                doc += decode(p);
                if (doc != list[start+i].first || int(decode(p)) != list[start+i].second)
                    throw runtime_error("VByte mismatch");
            }
            dict << index.tellp() << " " << bound << " " << last << " " << count << "\n";
            index.write((char*)buf.data(), buf.size());
        }
    }
}

struct Cursor {
    const Term* term;
    const Byte* data;
    const Byte* pos;
    int block = -1, remaining = 0, doc = 0, tf = 0;

    const Block& current() const { return term->blocks[block]; }
    void nextBlock() {
        block++;
        if (block == int(term->blocks.size())) {
            doc = INT_MAX;
            return;
        }
        pos = data + current().offset;
        remaining = current().count;
        doc = 0;
        next();
    }
    void next() {
        if (!remaining) return nextBlock();
        doc += decode(pos);
        tf = decode(pos);
        remaining--;
    }
};

struct Index {
    Mapping postings{"run/postings.bin"}, tokens{"run/tokens.bin"};
    vector<int> external;
    vector<size_t> offsets{0};
    vector<Term> terms;
    unordered_map<string, int> ids;
    double avg, k1, b;

    Index() {
        ifstream meta("run/meta.txt"), dict("run/dict.txt");
        int id, n;
        while (meta >> id >> n) {
            external.push_back(id);
            offsets.push_back(offsets.back() + n);
        }
        string word;
        dict >> avg >> k1 >> b >> n;
        terms.resize(n);
        while (dict >> word >> id) {
            ids[word] = id;
            dict >> terms[id].idf >> n;
            terms[id].blocks.resize(n);
            for (auto& block : terms[id].blocks)
                dict >> block.offset >> block.bound >> block.last >> block.count;
        }
    }

    span<const int> document(int d) const {
        return {(const int*)tokens.data + offsets[d], offsets[d+1] - offsets[d]};
    }

    Hits search(const vector<int>& query, int k, bool prune) const {
        thread_local vector<Cursor> cursors;
        thread_local Hits heap;
        heap.clear();
        heap.reserve(k+1);
        cursors.clear();
        for (int id : query) {
            if (id < 0) continue;
            cursors.push_back({&terms[id], postings.data});
            cursors.back().nextBlock();
        }
        while (true) {
            int d = INT_MAX, end = INT_MAX;
            for (auto& c : cursors) {
                d = min(d, c.doc);
                if (c.doc != INT_MAX) end = min(end, c.current().last);
            }
            if (d == INT_MAX) break;
            if (prune && int(heap.size()) == k) {
                double upper = 0;
                for (auto& c : cursors)
                    if (c.doc <= end) upper += c.current().bound;
                if (upper < heap.front().first) {
                    for (auto& c : cursors) {
                        if (c.doc > end) continue;
                        if (c.current().last == end) c.nextBlock();
                        else while (c.doc <= end) c.next();
                    }
                    continue;
                }
            }
            double score = 0;
            for (auto& c : cursors) {
                if (c.doc != d) continue;
                score += bm25(c.term->idf, c.tf, document(d).size(), avg, k1, b);
                c.next();
            }
            heap.emplace_back(score, d);
            push_heap(heap.begin(), heap.end(), greater<Hit>());
            if (int(heap.size()) > k) {
                pop_heap(heap.begin(), heap.end(), greater<Hit>());
                heap.pop_back();
            }
        }
        sort(heap.begin(), heap.end(), greater<Hit>());
        return heap;
    }
};
