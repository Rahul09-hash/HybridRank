#pragma once
#include "index.h"
#include <numeric>

struct Candidate {
    int lex = 501, dense = 501;
    double rrf = 0, linear = 0;
};

double scaled(const Hits& hits, int i) {
    double range = hits.front().first - hits.back().first;
    return range ? (hits[i].first - hits.back().first) / range : 1;
}

using Pool = unordered_map<int, Candidate>;

Hits fuse(const Hits& lex, const Hits& dense, Pool& pool, int constant, double alpha, bool linear) {
    pool.clear();
    for (int i = 0; i < int(lex.size()); i++) {
        auto& c = pool[lex[i].second];
        c.lex = i+1;
        c.rrf += 1. / (constant+i+1);
        c.linear += alpha * scaled(lex, i);
    }
    for (int i = 0; i < int(dense.size()); i++) {
        auto& c = pool[dense[i].second];
        c.dense = i+1;
        c.rrf += 1. / (constant+i+1);
        c.linear += (1-alpha) * scaled(dense, i);
    }
    Hits hits;
    hits.reserve(pool.size());
    for (auto& [d,c] : pool) hits.emplace_back(linear ? c.linear : c.rrf, d);
    sort(hits.begin(), hits.end(), greater<Hit>());
    return hits;
}

using Row = array<float,19>;

Row features(const Index& idx, const vector<int>& query, int d, const Candidate& c,
             const float* embedding, const float* vectorData) {
    auto doc = idx.document(d);
    int n = max(1, int(doc.size()));
    int m = max(1, int(query.size()));
    double bm = 0, sum = 0, high = 0, covered = 0;
    int matches = 0, first = n, bigrams = 0, span = n;
    thread_local vector<int> last, count;
    last.assign(m, -1);
    count.assign(m, 0);
    for (int i = 0; i < int(doc.size()); i++) {
        for (int j = 0; j < int(query.size()); j++) {
            if (doc[i] != query[j]) continue;
            if (i && j && doc[i-1] == query[j-1]) bigrams++;
            first = min(first, i);
            if (!count[j]++) {
                matches++;
                span = n;
            }
            last[j] = i;
            int left = i;
            for (int p : last) if (p >= 0) left = min(left, p);
            span = min(span, i-left+1);
        }
    }
    for (int j = 0; j < int(query.size()); j++) {
        if (query[j] < 0) continue;
        double idf = idx.terms[query[j]].idf;
        high = max(high, idf);
        sum += idf;
        if (count[j]) {
            covered += idf;
            bm += bm25(idf, count[j], n, idx.avg, idx.k1, idx.b);
        }
    }
    float cosine = inner_product(embedding, embedding+384, vectorData, 0.f);
    return {float(bm), 0, cosine, 0, float(c.rrf), float(c.lex), float(c.dense),
            float(abs(c.lex-c.dense)), float(c.lex <= 500 && c.dense <= 500),
            float(matches)/m, float(covered/max(sum, 1e-9)), float(bigrams), float(first)/n,
            float(span), float(m), float(doc.size()), float(m)/n, float(sum/m), float(high)};
}

void standardize(vector<Row>& rows, int column) {
    double sum = 0, square = 0;
    for (auto& row : rows) {
        double x = row[column];
        sum += x;
        square += x*x;
    }
    double mean = sum/rows.size();
    double sd = sqrt(max(1e-12, square/rows.size() - mean*mean));
    for (auto& row : rows) row[column+1] = (row[column]-mean)/sd;
}
