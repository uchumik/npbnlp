#ifndef NPB_CSR_PAYLOAD_H
#define NPB_CSR_PAYLOAD_H

#include "canonical_huffman.h"
#include <algorithm>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace npb {
struct csr_item { uint16_t rank; double value; };
struct csr_record { double a, d; std::vector<csr_item> items; };
struct csr_found { bool found; double value; };

class csr_payload {
	struct block_index { uint16_t first_rank; uint64_t offset; uint64_t values_offset; };
	struct record_index { uint64_t offset; uint32_t ad_rank; uint32_t n; uint8_t k_rank; std::vector<block_index> blocks; };
	std::vector<std::pair<double,double>> ad_dict_;
	std::vector<uint64_t> direct_values_, tail_values_;
	canonical_huffman huff_;
	unsigned k_ad_=0, tail_bits_=0;
	std::vector<uint64_t> stream_;
	uint64_t bit_length_=0;
	std::vector<record_index> records_;
public:
	uint64_t bit_length() const { return bit_length_; }
	const std::vector<uint64_t>& words() const { return stream_; }
	const std::vector<std::pair<double,double>>& ad_dictionary() const { return ad_dict_; }
	const std::vector<uint64_t>& tail() const { return tail_values_; }
	void encode(const std::vector<csr_record>& records) {
		records_.clear(); ad_dict_.clear(); direct_values_.clear();tail_values_.clear();stream_.clear();bit_length_=0;
		std::map<std::pair<uint64_t,uint64_t>,uint64_t> ad_freq;
		std::map<uint64_t,uint64_t> val_freq;
		for(const auto&r:records){++ad_freq[{double_bits(r.a),double_bits(r.d)}]; for(const auto&i:r.items)++val_freq[double_bits(i.value)];}
		std::vector<std::pair<std::pair<uint64_t,uint64_t>,uint64_t>> ads(ad_freq.begin(),ad_freq.end());
		std::sort(ads.begin(),ads.end(),[](auto a,auto b){return a.second!=b.second?a.second>b.second:a.first<b.first;});
		std::vector<uint64_t> ad_ranks;for(auto x:ads){ad_dict_.push_back({bits_double(x.first.first),bits_double(x.first.second)});ad_ranks.push_back(x.second);}
		k_ad_=eg_best_k(ad_ranks);
		std::vector<std::pair<uint64_t,uint64_t>> vals(val_freq.begin(),val_freq.end());
		std::sort(vals.begin(),vals.end(),[](auto a,auto b){return a.second!=b.second?a.second>b.second:a.first<b.first;});
		if(vals.size()<=1023){for(auto x:vals)direct_values_.push_back(x.first);}
		else {for(size_t i=0;i<1023;++i)direct_values_.push_back(vals[i].first);for(size_t i=1023;i<vals.size();++i)tail_values_.push_back(vals[i].first);}
		std::vector<std::pair<uint64_t,uint64_t>> hf;for(size_t i=0;i<direct_values_.size();++i){auto it=val_freq.find(direct_values_[i]);hf.push_back({i,it->second});}
		if(!tail_values_.empty()){uint64_t f=0;for(auto b:tail_values_)f+=val_freq[b];hf.push_back({direct_values_.size(),f});}
		huff_.build(hf);tail_bits_=0;while((uint64_t(1)<<tail_bits_)<tail_values_.size())++tail_bits_;
		bit_writer out;
		for(size_t ri=0;ri<records.size();++ri){const auto&r=records[ri]; record_index ix;ix.offset=out.bits;
			uint32_t ai=0;while(ai<ad_dict_.size()&&(double_bits(ad_dict_[ai].first)!=double_bits(r.a)||double_bits(ad_dict_[ai].second)!=double_bits(r.d)))++ai;
			if(ai==ad_dict_.size())throw "missing AD dictionary entry";ix.ad_rank=ai;eg_write(out,ai,k_ad_);
			ix.n=r.items.size();eg_write(out,ix.n,0);if(ix.n){std::vector<uint64_t> gaps;for(size_t j=1;j<r.items.size();++j){if(r.items[j].rank<=r.items[j-1].rank)throw "items must be rank sorted";gaps.push_back(uint64_t(r.items[j].rank-r.items[j-1].rank-1));}ix.k_rank=eg_best_k(gaps);out.put(ix.k_rank,5);
				uint64_t data_start=out.bits;uint16_t prev=0;				for(size_t b=0;b<ix.n;b+=32){size_t m=std::min<size_t>(32,ix.n-b); block_index bi;bi.first_rank=r.items[b].rank;bi.offset=out.bits-data_start;
					if(b==0){out.put(r.items[0].rank,16);prev=r.items[0].rank;for(size_t j=1;j<m;++j){eg_write(out,uint64_t(r.items[j].rank-prev-1),ix.k_rank);prev=r.items[j].rank;}}
					else {prev=r.items[b].rank;for(size_t j=1;j<m;++j){eg_write(out,uint64_t(r.items[b+j].rank-prev-1),ix.k_rank);prev=r.items[b+j].rank;}}
					bi.values_offset=out.bits-data_start;
					for(size_t j=0;j<m;++j){uint64_t v=double_bits(r.items[b+j].value);auto di=std::find(direct_values_.begin(),direct_values_.end(),v);size_t sym;if(di!=direct_values_.end())sym=di-direct_values_.begin();else {auto ti=std::find(tail_values_.begin(),tail_values_.end(),v);if(ti==tail_values_.end())throw "missing value symbol";sym=direct_values_.size();}huff_.encode(out,sym);if(sym==direct_values_.size()&&!tail_values_.empty())out.put(std::find(tail_values_.begin(),tail_values_.end(),v)-tail_values_.begin(),tail_bits_);}
					ix.blocks.push_back(bi);
				}
			}
			records_.push_back(std::move(ix));
		}
		bit_length_=out.bits;stream_=std::move(out.words);stream_.resize((bit_length_+63)/64+1,0);
	}
	std::pair<double,double> ad(uint32_t local) const {if(local>=records_.size())throw "record index out of range";auto&x=ad_dict_.at(records_[local].ad_rank);return x;}
	csr_found find(uint32_t local,uint16_t rank) const {
		if(local>=records_.size())throw "record index out of range";const auto&ix=records_[local];if(!ix.n)return {false,0};
		uint64_t data=ix.offset;bit_reader head(stream_.data(),bit_length_,ix.offset);eg_read(head,k_ad_);eg_read(head,0);head.get(5);data=head.pos;
		auto it=std::upper_bound(ix.blocks.begin(),ix.blocks.end(),rank,[](uint16_t r,const block_index&b){return r<b.first_rank;});if(it==ix.blocks.begin())return {false,0};--it;
		size_t b=it-ix.blocks.begin(), start=b*32,m=std::min<uint32_t>(32,ix.n-start);bit_reader rd(stream_.data(),bit_length_,data+it->offset);uint16_t cur;
		if(b==0)cur=rd.get(16);else cur=it->first_rank;
		if(cur==rank){rd.seek(data+it->values_offset);return {true,read_value(rd)};}if(cur>rank)return {false,0};
		for(size_t j=1;j<m;++j){cur=uint16_t(cur+1+eg_read(rd,ix.k_rank));if(cur==rank){uint64_t value_pos=data+it->values_offset;bit_reader vr(stream_.data(),bit_length_,value_pos);for(size_t z=0;z<j;++z)skip_value(vr);return {true,read_value(vr)};}if(cur>rank)return {false,0};}
		return {false,0};
	}
	std::vector<csr_item> decode_items(uint32_t local) const {if(local>=records_.size())throw "record index out of range";const auto&ix=records_[local];std::vector<uint16_t> ranks; ranks.reserve(ix.n);if(!ix.n)return {};uint64_t data=ix.offset;bit_reader rd(stream_.data(),bit_length_);rd.seek(data);eg_read(rd,k_ad_);eg_read(rd,0);rd.get(5);data=rd.pos;uint16_t cur=rd.get(16);ranks.push_back(cur);for(size_t j=1;j<ix.n;++j){if(j%32==0){size_t b=j/32;cur=ix.blocks[b].first_rank;}else cur=uint16_t(cur+1+eg_read(rd,ix.k_rank));ranks.push_back(cur);}
		std::vector<csr_item> out;out.reserve(ix.n);for(size_t b=0;b<ix.blocks.size();++b){size_t m=std::min<size_t>(32,ix.n-b*32);bit_reader vr(stream_.data(),bit_length_,data+ix.blocks[b].values_offset);for(size_t j=0;j<m;++j)out.push_back({ranks[b*32+j],bits_double(read_value_bits(vr))});}return out;}
private:
	uint64_t read_value_bits(bit_reader&rd) const {size_t s=huff_.decode(rd);if(s<direct_values_.size())return direct_values_[s];if(tail_values_.empty())throw "invalid escape symbol";return tail_values_.at(rd.get(tail_bits_));}
	double read_value(bit_reader&rd) const {return bits_double(read_value_bits(rd));}
	void skip_value(bit_reader&rd) const {(void)read_value_bits(rd);}
};
}
#endif
