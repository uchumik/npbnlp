#ifndef NPBNLP_DENSE_ID_TABLE_H
#define NPBNLP_DENSE_ID_TABLE_H
#include<vector>
#include<algorithm>
#include<cstdint>
#include<limits>
#include<stdexcept>
namespace npbnlp {
	class dense_id_table {
	public:
		inline static constexpr uint16_t missing = 0xffff;
		std::vector<uint32_t> rank_to_raw;
		std::vector<uint16_t> bmp;
		std::vector<std::pair<uint32_t,uint16_t> > supplementary;
		void build(std::vector<std::pair<uint32_t,uint64_t> >& frequencies) {
			std::sort(frequencies.begin(), frequencies.end(), [](const auto& a, const auto& b) {
				return a.second != b.second ? a.second > b.second : a.first < b.first;
			});
			if (frequencies.size() >= missing) throw "dense id space exceeds uint16_t";
			rank_to_raw.clear();
			rank_to_raw.reserve(frequencies.size());
			for (const auto& item : frequencies) rank_to_raw.push_back(item.first);
			build_lookup();
		}
		void build_lookup() {
			bmp.assign(65536, missing);
			supplementary.clear();
			for (uint32_t rank = 0; rank < rank_to_raw.size(); ++rank) {
				uint32_t raw = rank_to_raw[rank];
				if (raw < 65536) bmp[raw] = static_cast<uint16_t>(rank);
				else supplementary.emplace_back(raw, static_cast<uint16_t>(rank));
			}
			std::sort(supplementary.begin(), supplementary.end());
		}
		uint16_t dense(uint32_t raw) const {
			if (raw < 65536) return bmp.empty() ? missing : bmp[raw];
			auto it = std::lower_bound(supplementary.begin(), supplementary.end(), std::make_pair(raw, uint16_t(0)));
			return it != supplementary.end() && it->first == raw ? it->second : missing;
		}
	};
}
#endif
