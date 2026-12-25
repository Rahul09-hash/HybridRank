#include "features.h"
#include "neural.h"
#include <atomic>
#include <chrono>
#include <thread>
#include <iomanip>
using Clock = chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return chrono::duration<double,milli>(Clock::now()-start).count();
}

struct Query {
    string id, text;
};
struct Result {
    Hits hits;
    array<double,7> ms{};
};

struct Search {
    Index index;
    hnswlib::InnerProductSpace space{384};
    unique_ptr<hnswlib::HierarchicalNSW<float>> graph;
    Neural model;
    string mode;
    int depth, constant;
    double alpha;

    Search(string method, int k, int ef, int rrf, double weight):
        model(method != "bmw" && method != "daat", method == "rank"),
        mode(method), depth(k), constant(rrf), alpha(weight) {
        if (model.encoder) {
            graph = make_unique<hnswlib::HierarchicalNSW<float>>(&space, "run/graph.bin");
            graph->setEf(ef);
        }
    }

    Result run(const Query& q, ofstream* out = nullptr) {
        auto start = Clock::now();
        Result result;
        auto& ms = result.ms;
        auto words = tokenize(q.text);
        vector<int> query;
        for (auto& word : words) {
            auto it = index.ids.find(word);
            query.push_back(it == index.ids.end() ? -1 : it->second);
        }
        vector<int64_t> ids;
        if (graph) ids = model.pieces(words);
        ms[0] = elapsed(start);
        auto step = Clock::now();
        Hits lex, dense;
        if (mode != "dense") lex = index.search(query, graph ? 500 : 1000, mode != "daat");
        ms[1] = elapsed(step);
        if (!graph) {
            result.hits = move(lex);
            ms[5] = ms[6] = elapsed(start);
            return result;
        }
        step = Clock::now();
        auto v = model.embed(ids);
        size_t limit = mode == "dense" ? 1000 : 500;
        auto nearest = graph->searchKnn(v.data(), min(limit, index.external.size()));
        while (!nearest.empty()) {
            auto [dist, d] = nearest.top();
            dense.emplace_back(1-dist, d);
            nearest.pop();
        }
        reverse(dense.begin(), dense.end());
        ms[2] = elapsed(step);
        thread_local Pool pool;
        if (mode == "dense") result.hits = move(dense);
        else result.hits = fuse(lex, dense, pool, constant, alpha, mode == "linear");
        ms[5] = elapsed(start);
        if (mode == "rank" || mode == "mine") {
            step = Clock::now();
            auto& hits = result.hits;
            int n = min(depth, int(hits.size()));
            thread_local vector<Row> rows;
            rows.clear();
            rows.reserve(n);
            for (int i = 0; i < n; i++) {
                int d = hits[i].second;
                auto vectorData = (const float*)graph->getDataByInternalId(d);
                rows.push_back(features(index, query, d, pool.at(d), v.data(), vectorData));
            }
            standardize(rows, 0);
            standardize(rows, 2);
            ms[3] = elapsed(step);
            step = Clock::now();
            if (out) {
                for (int i = 0; i < n; i++) {
                    int id = index.external[hits[i].second];
                    out->write((char*)&id, 4);
                    out->write((char*)rows[i].data(), sizeof(Row));
                }
            } else {
                auto scores = model.predict(rows.front().data(), n);
                for (int i = 0; i < n; i++) hits[i].first = scores[i];
                stable_sort(hits.begin(), hits.begin()+n, [](Hit a, Hit b){ return a.first > b.first; });
            }
            ms[4] = elapsed(step);
        }
        ms[6] = elapsed(start);
        return result;
    }
};

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    string mode = argv[1];
    if (mode == "build") {
        build(stod(argv[2]), stod(argv[3]));
        Index idx;
        makeGraph(idx.external.size());
        return 0;
    }
    if (mode == "verify") {
        Index idx;
        mt19937 rng(42);
        for (int i = 0; i < 1000; i++) {
            vector<int> q;
            for (int j = 0; j < 5; j++) q.push_back(rng() % idx.terms.size());
            if (idx.search(q, 100, true) != idx.search(q, 100, false)) return 2;
        }
        return 0;
    }
    if (mode == "parity") {
        Neural model(false, true);
        vector<Row> rows(10000);
        ifstream in("run/check.bin", ios::binary);
        if (!in.read((char*)rows.data(), rows.size()*sizeof(Row))) return 3;
        auto scores = model.predict(rows.front().data(), rows.size());
        ofstream out("run/pred.bin", ios::binary);
        out.write((char*)scores.data(), scores.size()*4);
        return 0;
    }
    if (argc != 9) return 4;
    Search engine(mode, stoi(argv[3]), stoi(argv[4]), stoi(argv[5]), stod(argv[6]));
    if (string(argv[2]) == "-") {
        string text;
        while (getline(cin, text)) {
            auto result = engine.run({"0", text});
            for (int i = 0; i < min(engine.depth, int(result.hits.size())); i++)
                cout << engine.index.external[result.hits[i].second] << " ";
            cout << endl;
        }
        return 0;
    }
    ifstream file(argv[2]);
    vector<Query> queries;
    string line;
    while (getline(file, line)) {
        istringstream row(line);
        Query q;
        getline(row, q.id, '\t');
        getline(row, q.text, '\t');
        queries.push_back(q);
    }
    if (queries.empty()) return 5;
    cout << setprecision(10);
    if (mode == "mine") {
        ofstream out("run/pairs.bin", ios::binary);
        for (auto& q : queries) {
            auto r = engine.run(q, &out);
            cout << q.id << " " << min(engine.depth, int(r.hits.size())) << "\n";
        }
        return !out;
    }
    for (int i = 0; i < stoi(argv[8]); i++) engine.run(queries[i%queries.size()]);
    vector<Result> results(queries.size());
    atomic<size_t> next{0};
    vector<thread> workers;
    auto start = Clock::now();
    for (int j = 0; j < stoi(argv[7]); j++) {
        workers.emplace_back([&] {
            while (true) {
                size_t i = next++;
                if (i >= queries.size()) break;
                results[i] = engine.run(queries[i]);
            }
        });
    }
    for (auto& worker : workers) worker.join();
    cout << 1000 * queries.size()/elapsed(start) << "\n";
    for (size_t i = 0; i < queries.size(); i++) {
        cout << queries[i].id;
        for (double t : results[i].ms) cout << " " << t;
        for (auto [score,d] : results[i].hits) cout << " " << engine.index.external[d];
        cout << "\n";
    }
}
