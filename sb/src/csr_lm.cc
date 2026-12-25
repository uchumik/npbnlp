#include"csr_lm.h"
#include"math.h"
#include<cstdio>
#include<cstring>
#include<cmath>
#include<fstream>
using namespace std;
using namespace npbnlp;

csr_lm::csr_lm(int n):_n(n),_v(1) {}

int csr_lm::load(const char *file, bool /*infer_only*/) {
	ifstream in(file,ios::binary);if(!in)return 1;
	auto get=[&](auto&x){in.read((char*)&x,sizeof(x));if(!in)throw "failed to read CSR model";};
	char magic[8];uint32_t version,V,M,N,P;in.read(magic,8);if(!in)throw "failed to read CSR model";if(memcmp(magic,"NPBCSRA1",8))throw "invalid CSR model magic";get(version);get(V);get(M);get(N);get(P);
	if(version!=4)throw "unsupported CSR model version (version 4 required)";if(V==0||V>(uint32_t)INT32_MAX||M>65535||N==0)throw "unsupported CSR model header";
	vector<uint32_t> rank_to_raw(M);if(M)in.read((char*)rank_to_raw.data(),(streamsize)M*4);if(!in)throw "failed to read CSR rank table";
	_trie.allocate(N);in.read((char*)_trie.first_child.data(),((size_t)N+1)*4);in.read((char*)_trie.sym.data(),(size_t)N*2);uint32_t words;get(words);if(words!=(N+63)/64)throw "invalid CSR terminal bit count";in.read((char*)_trie.has_terminal.data(),(streamsize)words*8);in.read((char*)_trie.rank_dir.data(),((size_t)words+1)*4);if(!in)throw "truncated CSR trie";_trie.validate();if(_trie.rank_dir.back()!=P)throw "invalid CSR payload count";
	uint32_t L;get(L);if(L>UINT32_MAX/4)throw "invalid CSR level count";_level_payload_offset.resize((size_t)L+1);for(auto&x:_level_payload_offset)get(x);if(_level_payload_offset.empty()||_level_payload_offset.front()!=0||_level_payload_offset.back()!=P)throw "invalid CSR level payload offsets";for(size_t i=1;i<_level_payload_offset.size();++i)if(_level_payload_offset[i]<_level_payload_offset[i-1])throw "nonmonotonic CSR level payload offsets";
	_payload.resize(L);for(size_t i=0;i<L;++i){_payload[i].read(in);if(_payload[i].size()!=_level_payload_offset[i+1]-_level_payload_offset[i])throw "CSR level payload count mismatch";}
	_raw_to_rank.clear();_raw_to_rank.reserve(M);for(uint32_t i=0;i<M;++i)_raw_to_rank.emplace(rank_to_raw[i],(uint16_t)i);_v=(int)V;
	// contexts are 0..n-1 symbols long, so the number of levels is the order
	_n=(int)L;return 0;
}

template<class Seq> double csr_lm::_lp_seq(Seq& s,int i,int n){
	double lp=-log((double)_v);if(n==0)return lp;vector<pair<int,uint32_t>> z;uint32_t node=0;int len=0;if(_trie.terminal(node))z.emplace_back(0,_trie.payload_index(node));
	for(int j=i-1;j>i-n;--j){auto it=_raw_to_rank.find((uint32_t)s[j]);if(it==_raw_to_rank.end())break;int32_t child=_trie.child(node,it->second);if(child<0)break;node=(uint32_t)child;++len;if(_trie.terminal(node))z.emplace_back(len,_trie.payload_index(node));}
	auto target=_raw_to_rank.find((uint32_t)s[i]);for(const auto&entry:z){int depth=entry.first;uint32_t p=entry.second;if(depth<0||(size_t)depth+1>=_level_payload_offset.size()||p<_level_payload_offset[depth]||p>=_level_payload_offset[depth+1])throw "CSR payload level mismatch";uint32_t local=p-_level_payload_offset[depth];auto ad=_payload[depth].ad(local);lp+=log(ad.first)-log(ad.second);if(target!=_raw_to_rank.end()){auto found=_payload[depth].find(local,target->second);if(found.found&&found.value>0.0)lp=math::lse(lp,log(found.value)-log(ad.second));}}
	return lp;
}
double csr_lm::_lp(word&w,int i,int n){return _lp_seq(w,i,n);}
double csr_lm::_lp(sentence&s,int i,int n){return _lp_seq(s,i,n);}
double csr_lm::lp(word&w){double result=0;for(auto i=0;i<=w.len;++i)result+=lp(w,i);return result;}
double csr_lm::lp(sentence&s){double result=0;for(auto i=0;i<=s.size();++i)result+=lp(s,i);return result;}
double csr_lm::lp(word&w,int i){return _lp(w,i,_n);}
double csr_lm::lp(sentence&s,int i){return _lp(s,i,_n);}
