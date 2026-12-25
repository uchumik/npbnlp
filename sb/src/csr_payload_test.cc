#include "csr_payload.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>

using namespace npb;
static void eg_tests(){
	assert(eg_best_k({})==0);assert(eg_best_k({0})==0);
	for(uint64_t x: std::vector<uint64_t>{0,1,2,63,64,65535,UINT64_C(1)<<40,UINT64_MAX>>1})for(unsigned k:{0U,1U,7U,31U,63U}){bit_writer w;eg_write(w,x,k);w.words.resize((w.bits+63)/64+1,0);bit_reader r(w.words.data(),w.bits);assert(eg_read(r,k)==x);}
	std::vector<uint64_t> xs={0,1,3,5,100,100000};unsigned k=eg_best_k(xs);uint64_t got=0;for(auto x:xs)got+=eg_cost(x,k);for(unsigned j=0;j<64;++j){uint64_t z=0;for(auto x:xs)z+=eg_cost(x,j);assert(got<=z);}
}
static void huff_tests(){
	for(size_t u:{0U,1U,1022U,1023U,1024U,1025U,1026U}){canonical_huffman h;std::vector<std::pair<uint64_t,uint64_t>> f;for(size_t i=0;i<u;++i)f.push_back({i, i<4?1000000:1});h.build(f);assert(h.length.size()==u);assert(h.kraft_ok());}
	canonical_huffman h;h.build({{double_bits(-0.0),1},{double_bits(+0.0),1}});assert(h.symbols.size()==2);assert(h.symbols[0]!=h.symbols[1]);assert(h.kraft_ok());
}
static void payload_tests(){
	csr_payload empty;empty.encode({});assert(empty.bit_length()==0);
	for(size_t n:{0U,1U,31U,32U,33U,63U,64U,65U,4097U}){csr_record r{2.5,0.75,{}};for(size_t i=0;i<n;++i)r.items.push_back({uint16_t(i*2),double(i%5)+0.25});csr_payload p;p.encode({r});std::stringstream ss(std::ios::in|std::ios::out|std::ios::binary);p.write(ss);std::string bytes=ss.str();uint32_t nb;std::memcpy(&nb,bytes.data()+bytes.size()-4-(n>32?18*((n+31)/32):0),4);uint32_t expected=n>32?(uint32_t)(1+(uint64_t)(n-1)/32):0;assert(nb==expected);csr_payload q;ss.seekg(0);q.read(ss);auto decoded=q.decode_items(0);assert(decoded.size()==n);assert(double_bits(q.ad(0).first)==double_bits(r.a));for(size_t i=0;i<n;++i){assert(decoded[i].rank==r.items[i].rank&&double_bits(decoded[i].value)==double_bits(r.items[i].value));auto x=q.find(0,uint16_t(i*2));assert(x.found&&double_bits(x.value)==double_bits(r.items[i].value));}assert(!q.find(0,1).found);assert(!q.find(0,65535).found);}
	for(size_t n:{10U,33U}){csr_record r{1,2,{}};for(size_t i=0;i<n;++i)r.items.push_back({uint16_t(i*2),double(i)+.5});csr_payload p;p.encode({r});std::stringstream ss(std::ios::in|std::ios::out|std::ios::binary);p.write(ss);std::string bytes=ss.str();size_t nbpos=bytes.size()-4-(n>32?18*2:0);for(uint32_t bad=(n>32?0:1);bad<=1;++bad){std::string malformed=bytes;std::memcpy(&malformed[nbpos],&bad,4);std::stringstream broken(malformed,std::ios::in|std::ios::binary);bool rejected=false;try{csr_payload q;q.read(broken);}catch(const char*){rejected=true;}assert(rejected);}}
	std::vector<csr_record> tail_records;for(size_t i=0;i<1024;++i)tail_records.push_back({1,2,{{uint16_t(i),double(i)+0.5}}});csr_record small_escape{1,2,{}};for(size_t i=0;i<32;++i)small_escape.items.push_back({uint16_t(i),double(i)+0.5});small_escape.items[17].value=50000.25;tail_records.push_back(small_escape);csr_payload small_tail;small_tail.encode(tail_records);auto small_decoded=small_tail.decode_items(1024);assert(small_decoded.size()==32);for(size_t i=0;i<32;++i){assert(small_decoded[i].rank==small_escape.items[i].rank&&double_bits(small_decoded[i].value)==double_bits(small_escape.items[i].value));auto x=small_tail.find(1024,(uint16_t)i);assert(x.found&&double_bits(x.value)==double_bits(small_escape.items[i].value));}
	csr_record unique{2.5,0.75,{}};for(size_t i=0;i<5000;++i)unique.items.push_back({uint16_t(i),double((i*997)%5000)+0.125});csr_payload escaped;escaped.encode({unique});assert(escaped.tail().size()==5000-1023);auto decoded=escaped.decode_items(0);assert(decoded.size()==unique.items.size());for(size_t i=0;i<unique.items.size();++i){assert(decoded[i].rank==unique.items[i].rank);assert(double_bits(decoded[i].value)==double_bits(unique.items[i].value));}for(size_t i:{32U,63U,64U,65U,4095U,4096U,4097U,4999U}){uint64_t bits=double_bits(unique.items[i].value);assert(std::find(escaped.tail().begin(),escaped.tail().end(),bits)!=escaped.tail().end());auto x=escaped.find(0,uint16_t(i));assert(x.found&&double_bits(x.value)==bits);}
	for(size_t u:{1U,1022U,1023U,1024U,1025U,1026U}){std::vector<csr_record> rs;for(size_t i=0;i<u;++i)rs.push_back({1,2,{{uint16_t(i),double(i)+0.5}}});csr_payload q;q.encode(rs);for(size_t i=0;i<u;++i){auto back=q.decode_items(i);if(back.size()!=1||back[0].rank!=i)std::cerr<<"rank mismatch "<<i<<"\n";auto v=q.find(i,uint16_t(i));if(!(v.found&&double_bits(v.value)==double_bits(double(i)+0.5))){std::cerr<<"U="<<u<<" i="<<i<<" found="<<v.found<<" got="<<v.value<<"\n";assert(false);}}}
	{std::vector<csr_record> same(65536,csr_record{1,2,{{7,0.5}}});csr_payload q;q.encode(same);assert(q.bit_length()<=UINT64_C(65536)*25);assert(q.find(65535,7).found);}
	csr_record emptyr{0,0,{}};csr_payload p;p.encode({emptyr});assert(p.decode_items(0).empty());
	csr_record longr{1,2,{}};for(unsigned i=0;i<8000;++i)longr.items.push_back({uint16_t(i),double(i)});p.encode({longr});assert(p.bit_length()>65536);assert(p.find(0,7999).found);
	csr_record zeros{1,1,{{1,-0.0},{2,+0.0}}};p.encode({zeros});auto d=p.decode_items(0);assert(double_bits(d[0].value)!=double_bits(d[1].value));
	csr_record a{1,2,{{4,4.0},{9,9.0},{12,12.0}}};p.encode({a});assert(!p.find(0,3).found&&!p.find(0,5).found&&!p.find(0,13).found);
}
int main(){try{eg_tests();huff_tests();payload_tests();std::cout<<"csr payload tests passed\n";}catch(const char* e){std::cerr<<"failure: "<<e<<"\n";return 1;}}
