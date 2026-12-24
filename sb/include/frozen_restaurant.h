#ifndef NPBNLP_FROZEN_RESTAURANT_H
#define NPBNLP_FROZEN_RESTAURANT_H
#include<vector>
#include<algorithm>
#include<cstdio>
#include<utility>
namespace npbnlp {
	class frozen_restaurant {
		public:
			frozen_restaurant():n(-1),A(0),D(1) {}
			int n;
			double A;
			double D;
			std::vector<std::pair<unsigned int,double> > items;
			double v(unsigned int key) const {
				auto it = std::lower_bound(items.begin(), items.end(), key,
					[](const std::pair<unsigned int,double>& e, unsigned int k){ return e.first < k; });
				return it != items.end() && it->first == key ? it->second : 0.0;
			}
			static void key_writer(unsigned int& c, FILE *fp) { fwrite(&c, sizeof(unsigned int), 1, fp); }
			static void key_reader(unsigned int& c, FILE *fp) { fread(&c, sizeof(unsigned int), 1, fp); }
			static void val_writer(frozen_restaurant& r, FILE *fp) {
				fwrite(&r.n, sizeof(int), 1, fp);
				fwrite(&r.A, sizeof(double), 1, fp);
				fwrite(&r.D, sizeof(double), 1, fp);
				int size = (int)r.items.size();
				fwrite(&size, sizeof(int), 1, fp);
				for (auto& kv : r.items) {
					fwrite(&kv.first, sizeof(unsigned int), 1, fp);
					fwrite(&kv.second, sizeof(double), 1, fp);
				}
			}
			static void val_reader(frozen_restaurant& r, FILE *fp) {
				fread(&r.n, sizeof(int), 1, fp);
				fread(&r.A, sizeof(double), 1, fp);
				fread(&r.D, sizeof(double), 1, fp);
				int size = 0;
				fread(&size, sizeof(int), 1, fp);
				if (size < 0) throw "invalid frozen restaurant size";
				r.items.resize(size);
				for (auto i = 0; i < size; ++i) {
					fread(&r.items[i].first, sizeof(unsigned int), 1, fp);
					fread(&r.items[i].second, sizeof(double), 1, fp);
				}
			}
	};
}
#endif
