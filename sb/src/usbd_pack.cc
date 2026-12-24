#include"frozen_restaurant.h"
#include"hpy.h"
#include"sda.h"
#include<algorithm>
#include<chrono>
#include<fstream>
#include<iostream>
#include<sys/resource.h>
#include<string>
using namespace std;
using namespace npbnlp;

static vector<double> *discounts = nullptr;
static vector<double> *strengths = nullptr;

static void convert_restaurant(frozen_restaurant& out, FILE *fp) {
	int n = -1, tables = 0, stop = 0, pass = 0, size = 0;
	long customers = 0;
	if (fread(&n, sizeof(int), 1, fp) != 1 || fread(&tables, sizeof(int), 1, fp) != 1 || fread(&customers, sizeof(long), 1, fp) != 1 || fread(&stop, sizeof(int), 1, fp) != 1 || fread(&pass, sizeof(int), 1, fp) != 1 || fread(&size, sizeof(int), 1, fp) != 1)
		throw "failed to read source restaurant";
	out.n = n;
	if (n < 0) return;
	if (n >= (int)discounts->size() || n >= (int)strengths->size()) throw "restaurant depth exceeds HPYLM hyperparameters";
	out.A = (*strengths)[n] + (*discounts)[n] * tables;
	out.D = (*strengths)[n] + customers;
	for (int i = 0; i < size; ++i) {
		unsigned int key = 0;
		int anum = 0, table_size = 0;
		long customer = 0;
		if (fread(&key, sizeof(unsigned int), 1, fp) != 1 || fread(&anum, sizeof(int), 1, fp) != 1 || fread(&customer, sizeof(long), 1, fp) != 1 || fread(&table_size, sizeof(int), 1, fp) != 1)
			throw "failed to read source arrangement";
		if (table_size < 0 || fseek(fp, (long)table_size*sizeof(int), SEEK_CUR) != 0) throw "failed to skip source table data";
		out.items.emplace_back(key, (double)customer - (*discounts)[n] * table_size);
	}
	stable_sort(out.items.begin(), out.items.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
}

class frozen_sda : public sda<frozen_restaurant> {
	public:
		frozen_sda():sda<frozen_restaurant>(0) {}
		vector<long> leaf_nodes() {
			vector<long> leaves(_value.size(), -1);
			for (long i = 1; i < (long)_base.size(); ++i)
				if (_base[i] < 0 && _check[i] >= 0) {
					long id = -_base[i];
					if (id >= 0 && id < (long)leaves.size()) leaves[id] = i;
				}
			return leaves;
		}
		int computed_depth(long id, const vector<long>& leaves) {
			long leaf = leaves[id];
			if (leaf < 0) return -1;
			vector<long> path;
			long p = leaf;
			while (p != 0) {
				path.push_back(p);
				p = _check[p];
				if (p < 0 || p >= (long)_base.size()) return -1;
			}
			int depth = 0;
		int remaining = 0;
			for (auto it = path.rbegin(); it != path.rend(); ++it) {
				long parent = _check[*it];
				long edge = *it - _base[parent];
				if (remaining > 0) {
					--remaining;
				} else if (edge != 1) {
					++depth;
					int first = (int)edge - 2;
					if (first >= 0x80 && first < 0xc0) remaining = 1;
					else if (first >= 0xc0 && first < 0xe0) remaining = 2;
					else if (first >= 0xe0 && first < 0xf0) remaining = 3;
				}
			}
			return depth;
		}
		int max_code() { return _c.id(); }
};

int main(int argc, char **argv) {
	if (argc != 3) {
		cerr << "usage: usbd_pack <input.model> <output.frozen>" << endl;
		return 1;
	}
	auto started = chrono::steady_clock::now();
	try {
		string input = argv[1], output = argv[2];
		ifstream source(input, ios::binary);
		ofstream dest(output, ios::binary | ios::trunc);
		if (!source || !dest) throw "failed to open model files";
		dest << source.rdbuf();
		if (!source.eof() && source.fail()) throw "failed to copy usbd model";
		source.close(); dest.close();
		string lm_path = input + ".lm", nz_path = lm_path + ".nz";
		FILE *fp = fopen(lm_path.c_str(), "rb");
		if (!fp) throw "failed to open source HPYLM";
		int n = 0, v = 0, dsz = 0, ssz = 0;
		if (fread(&n, sizeof(int), 1, fp) != 1 || fread(&v, sizeof(int), 1, fp) != 1 || fread(&dsz, sizeof(int), 1, fp) != 1) throw "failed to read source HPYLM header";
		vector<double> discount(dsz), strength;
		if (dsz && fread(discount.data(), sizeof(double), dsz, fp) != (size_t)dsz) throw "failed to read discounts";
		if (fread(&ssz, sizeof(int), 1, fp) != 1) throw "failed to read strengths size";
		strength.resize(ssz);
		if (ssz && fread(strength.data(), sizeof(double), ssz, fp) != (size_t)ssz) throw "failed to read strengths";
		fclose(fp);
		int outer_n = 0;
		fp = fopen(input.c_str(), "rb");
		if (!fp || fread(&outer_n, sizeof(int), 1, fp) != 1) throw "failed to read usbd model order";
		fclose(fp);
		if (outer_n != n) throw "usbd and HPYLM orders differ";
		discounts = &discount; strengths = &strength;
		sda<restaurant> source_da(3);
		if (source_da.load(nz_path.c_str(), restaurant::val_reader_compact, restaurant::key_reader) != 0) throw "failed to load source restaurant DA";
		long source_nodes = 0, source_items = 0;
		for (long id = 1; id < source_da.end()-source_da.begin(); ++id) {
			if (source_da.is_erased(id)) continue;
			auto& r = source_da.val(id);
			if (r.n < 0) continue;
			++source_nodes;
			source_items += r.arrangements->size();
		}
		frozen_sda frozen;
		if (frozen.load(nz_path.c_str(), convert_restaurant, frozen_restaurant::key_reader) != 0) throw "failed to load source restaurant DA";
		if (source_da.end()-source_da.begin() != frozen.end()-frozen.begin()) throw "source and frozen DA value counts differ";
		long nodes = 0, items = 0;
		auto leaves = frozen.leaf_nodes();
		for (long id = 0; id < frozen.end()-frozen.begin(); ++id) {
			if (id == 0 || frozen.is_erased(id)) continue;
			auto& r = frozen.val(id);
			if (r.n < 0) continue;
			++nodes; items += r.items.size();
			int actual = frozen.computed_depth(id, leaves);
			if (actual != r.n) {
				cerr << "depth assertion failed: id=" << id << " restaurant.n=" << r.n << " traversal=" << actual << endl;
				exit(1);
			}
		}
		string out_nz = output + ".lm.nz";
		if (frozen.save(out_nz.c_str(), frozen_restaurant::val_writer, frozen_restaurant::key_writer) != 0) throw "failed to save frozen DA";
		string out_lm = output + ".lm";
		fp = fopen(out_lm.c_str(), "wb");
		if (!fp || fwrite(&n, sizeof(int), 1, fp) != 1 || fwrite(&v, sizeof(int), 1, fp) != 1) throw "failed to save frozen HPYLM header";
		fclose(fp);
		struct rusage usage;
		getrusage(RUSAGE_SELF, &usage);
		auto elapsed = chrono::duration<double>(chrono::steady_clock::now()-started).count();
		cerr << "source_nodes=" << source_nodes << " frozen_nodes=" << nodes << " source_items=" << source_items << " frozen_items=" << items << " depth_assert_violations=0 elapsed_seconds=" << elapsed << " peak_rss_kb=" << usage.ru_maxrss << endl;
	} catch (const char *e) {
		cerr << e << endl;
		return 1;
	}
	return 0;
}
