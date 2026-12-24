#ifndef NPB_CANONICAL_HUFFMAN_H
#define NPB_CANONICAL_HUFFMAN_H

#include "exp_golomb.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <queue>
#include <utility>
#include <unordered_map>

namespace npb {
inline uint64_t double_bits(double x) { uint64_t b; std::memcpy(&b, &x, 8); return b; }
inline double bits_double(uint64_t b) { double x; std::memcpy(&x, &b, 8); return x; }

class canonical_huffman {
public:
	std::vector<uint64_t> symbols;
	std::vector<uint8_t> length;
	std::vector<uint64_t> code;
	unsigned max_length = 0;
	std::vector<std::unordered_map<uint64_t,size_t>> decode_map;
	void prepare_decode() { decode_map.assign(max_length+1,{});for(size_t i=0;i<symbols.size();++i)if(length[i])decode_map[length[i]].emplace(code[i],i); }
	void build(const std::vector<std::pair<uint64_t,uint64_t>>& input) {
		symbols.clear(); length.clear(); code.clear(); max_length = 0;
		std::vector<std::pair<uint64_t,uint64_t>> f = input;
		std::sort(f.begin(), f.end(), [](auto a, auto b){ return a.first < b.first; });
		for (size_t i=1;i<f.size();++i) if (f[i-1].first==f[i].first) throw "duplicate Huffman symbol";
		if (f.size() > 4096) throw "too many Huffman symbols";
		for (auto p:f) symbols.push_back(p.first);
		if (f.size() <= 1) { length.assign(f.size(),0); code.assign(f.size(),0); return; }
		struct node { uint64_t freq; uint64_t min_symbol; uint64_t serial; int left,right,sym; };
		for (unsigned attempt=0; attempt<=64; ++attempt) {
			std::vector<node> nodes;
			struct item { uint64_t freq,min_symbol,serial; int id; };
			struct cmp { bool operator()(const item&a,const item&b)const { if(a.freq!=b.freq)return a.freq>b.freq; if(a.min_symbol!=b.min_symbol)return a.min_symbol>b.min_symbol; return a.serial>b.serial; } };
			std::priority_queue<item,std::vector<item>,cmp> q;
			uint64_t serial=0;
			for(size_t i=0;i<f.size();++i) { uint64_t fr=std::max<uint64_t>(1,f[i].second >> attempt); nodes.push_back({fr,f[i].first,serial,-1,-1,(int)i}); q.push({fr,f[i].first,serial++,(int)i}); }
			while(q.size()>1) { auto a=q.top();q.pop();auto b=q.top();q.pop(); uint64_t fr=UINT64_MAX-a.freq<b.freq?UINT64_MAX:a.freq+b.freq; int id=nodes.size(); nodes.push_back({fr,std::min(a.min_symbol,b.min_symbol),serial,a.id,b.id,-1}); q.push({fr,std::min(a.min_symbol,b.min_symbol),serial++,id}); }
			std::vector<uint8_t> lens(f.size());
			std::vector<std::pair<int,int>> st{{q.top().id,0}};
			while(!st.empty()){auto [id,d]=st.back();st.pop_back(); if(nodes[id].sym>=0) lens[nodes[id].sym]=d; else {st.push_back({nodes[id].right,d+1});st.push_back({nodes[id].left,d+1});}}
			unsigned mx=*std::max_element(lens.begin(),lens.end());
			if(mx<=12) { length=lens; max_length=mx; break; }
			if(attempt==64) throw "Huffman length limit exceeded";
		}
		std::vector<size_t> order(f.size()); for(size_t i=0;i<order.size();++i)order[i]=i;
		std::sort(order.begin(),order.end(),[&](size_t a,size_t b){return length[a]!=length[b]?length[a]<length[b]:symbols[a]<symbols[b];});
		code.assign(f.size(),0); uint64_t c=0; unsigned prev=length[order[0]];
		for(size_t j=0;j<order.size();++j){size_t i=order[j]; if(j)c=(c+1) << (length[i]-prev); code[i]=c;prev=length[i];}
		prepare_decode();
	}
	bool kraft_ok() const { if(symbols.size()<=1)return true; uint64_t sum=0; for(auto l:length){if(!l||l>12)return false;sum+=uint64_t(1)<<(12-l);} return sum<=(uint64_t(1)<<12); }
	void encode(bit_writer& out, size_t i) const { if(i>=symbols.size())throw "Huffman index out of range"; if(length[i])out.put(code[i],length[i]); }
	size_t decode(bit_reader& in) const { if(symbols.size()==1)return 0; uint64_t c=0; for(unsigned l=1;l<=max_length;++l){c=(c<<1)|in.get(1);auto it=decode_map[l].find(c);if(it!=decode_map[l].end())return it->second;} throw "invalid Huffman code"; }
};
}
#endif
