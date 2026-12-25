#include"csr_trie.h"
#include"dense_id_table.h"
#include"csr_payload.h"
#include<algorithm>
#include<chrono>
#include<cstdint>
#include<cstdio>
#include<cstring>
#include<fstream>
#include<iostream>
#include<limits>
#include<queue>
#include<unordered_map>
#include<sys/resource.h>
#include<unistd.h>
#include<filesystem>
#include<sys/stat.h>
using namespace std;
using namespace npbnlp;

struct raw_item { uint32_t key; int32_t n; int64_t customer; int32_t tables; };
struct raw_restaurant { int32_t n, tables; int64_t customer; int32_t stop, pass; vector<raw_item> items; };
struct da_file {
	int32_t nid, head, tail, listsize;
	vector<int32_t> base, check;
	vector<raw_restaurant> values;
	vector<uint32_t> code_to_raw;
};
// output written beside its destination; removed unless published
struct staged_file {
	string path, tmp;
	staged_file(const string& p):path(p),tmp(p+".tmp."+to_string((long)getpid())) {}
	~staged_file() { if (!tmp.empty()) unlink(tmp.c_str()); }
	bool publish() { if (rename(tmp.c_str(), path.c_str()) != 0) return false; tmp.clear(); return true; }
};

static void need(bool ok, const char *message) { if (!ok) throw message; }
template<class T> static T read_one(FILE *fp, const char *message) { T v; need(fread(&v, sizeof(T), 1, fp) == 1, message); return v; }
template<class T> static void write_one(ofstream& out, const T& v) { out.write((const char*)&v, sizeof(T)); need((bool)out, "failed to write CSR model"); }
static void read_bytes(FILE *fp, void *p, size_t n, const char *message) { if (n) need(fread(p, 1, n, fp) == n, message); }
static void skip_bytes(FILE *fp, uint64_t n) {
	while (n) { size_t step = (size_t)min<uint64_t>(n, 1u<<30); need(fseek(fp, (long)step, SEEK_CUR) == 0, "failed to skip serialized table"); n -= step; }
}
static da_file read_da(const string& path) {
	FILE *fp = fopen(path.c_str(), "rb"); need(fp != nullptr, "failed to open source DA file");
	try {
		char magic[8]; read_bytes(fp, magic, 8, "failed to read DA magic"); need(memcmp(magic, "DA2E2I32", 8) == 0, "invalid DA magic");
		int32_t version = read_one<int32_t>(fp, "failed to read DA version"); need(version == 1, "unsupported DA version");
		da_file d;
		d.nid=read_one<int32_t>(fp,"failed to read DA nid"); d.head=read_one<int32_t>(fp,"failed to read DA head"); d.tail=read_one<int32_t>(fp,"failed to read DA tail"); d.listsize=read_one<int32_t>(fp,"failed to read DA listsize");
		int32_t bs=read_one<int32_t>(fp,"failed to read base size"); need(bs>0,"invalid base size"); d.base.resize((size_t)bs); read_bytes(fp,d.base.data(),(size_t)bs*4,"failed to read base array");
		int32_t cs=read_one<int32_t>(fp,"failed to read check size"); need(cs>0,"invalid check size"); d.check.resize((size_t)cs); read_bytes(fp,d.check.data(),(size_t)cs*4,"failed to read check array");
		int32_t es=read_one<int32_t>(fp,"failed to read erased size"); need(es>=0,"invalid erased size"); if(es) skip_bytes(fp,(uint64_t)es*4);
		int32_t vs=read_one<int32_t>(fp,"failed to read value size"); need(vs>=0,"invalid value size"); d.values.resize((size_t)vs);
		for (int32_t i=0;i<vs;++i) {
			auto& r=d.values[(size_t)i]; r.n=read_one<int32_t>(fp,"failed to read restaurant depth"); r.tables=read_one<int32_t>(fp,"failed to read restaurant tables"); r.customer=read_one<int64_t>(fp,"failed to read restaurant customers"); r.stop=read_one<int32_t>(fp,"failed to read restaurant stop"); r.pass=read_one<int32_t>(fp,"failed to read restaurant pass");
			int32_t size=read_one<int32_t>(fp,"failed to read restaurant item count"); need(size>=0,"invalid restaurant item count"); r.items.resize((size_t)size);
			for (int32_t j=0;j<size;++j) { auto& a=r.items[(size_t)j]; a.key=read_one<uint32_t>(fp,"failed to read item key"); a.n=read_one<int32_t>(fp,"failed to read item depth"); a.customer=read_one<int64_t>(fp,"failed to read item customers"); a.tables=read_one<int32_t>(fp,"failed to read item table count"); need(a.tables>=0,"invalid item table count"); skip_bytes(fp,(uint64_t)a.tables*4); }
		}
		int32_t c_id=read_one<int32_t>(fp,"failed to read code id"); int32_t codes=read_one<int32_t>(fp,"failed to read code count"); need(c_id>=2&&codes>=0,"invalid code table header"); d.code_to_raw.assign((size_t)c_id,0);
		for(int32_t i=0;i<codes;++i){uint32_t raw=read_one<uint32_t>(fp,"failed to read code key"); int32_t id=read_one<int32_t>(fp,"failed to read code value"); need(id>=1&&id<c_id,"invalid symbol code id"); if(id>=2)d.code_to_raw[(size_t)id]=raw;}
		need(fgetc(fp)==EOF,"trailing bytes in source DA file"); fclose(fp); return d;
	} catch (...) { fclose(fp); throw; }
}
static int32_t terminal_value(const da_file& d, int32_t node) {
	if(node<0||(size_t)node>=d.base.size()) return -1;
	int64_t child=(int64_t)d.base[(size_t)node]+1;
	if(child>=0&&(size_t)child<d.check.size()&&d.check[(size_t)child]==node&&d.base[(size_t)child]<0) return -d.base[(size_t)child];
	return -1;
}
struct decoded_edge { uint32_t raw; int32_t target; uint32_t code; };
static vector<decoded_edge> logical_children(const da_file& d, int32_t parent, const vector<uint32_t>& offsets, const vector<int32_t>& children) {
	vector<decoded_edge> result;
	auto continuation=[&](auto&& self,int32_t node,uint32_t code,int remaining)->void{
		for(uint32_t p=offsets[(size_t)node];p<offsets[(size_t)node+1];++p){int32_t next=children[p];int64_t e=(int64_t)next-d.base[(size_t)node];if(e==1)continue;need(e>=2&&e<=257,"invalid DA continuation edge");uint32_t byte=(uint32_t)(e-2);need(byte<=255,"invalid DA continuation byte");uint32_t value=(code<<8)|byte;if(remaining==1){need(value>=2&&value<d.code_to_raw.size(),"decoded DA code has no symbol mapping");result.push_back({d.code_to_raw[value],next,value});}else self(self,next,value,remaining-1);}
	};
	for(uint32_t p=offsets[(size_t)parent];p<offsets[(size_t)parent+1];++p){
		int32_t n=children[p]; int64_t edge=(int64_t)n-d.base[(size_t)parent]; if(edge==1) continue; need(edge>=2,"invalid DA edge value");
		uint32_t b=(uint32_t)(edge-2), code=0; int bytes=1;
		if(b<0x80){code=b;}
		else if(b<0xc0){bytes=2;code=b&0x3f;}
		else if(b<0xe0){bytes=3;code=b&0x1f;}
		else if(b<0xf0){bytes=4;code=b&0x0f;}
		else throw "invalid DA UTF byte prefix";
		if(bytes==1){need(code>=2&&code<d.code_to_raw.size(),"decoded DA code has no symbol mapping");result.push_back({d.code_to_raw[code],n,code});}
		else continuation(continuation,n,code,bytes-1);
	}
	return result;
}
static void write_exact(ofstream& out,const void *p,size_t n){out.write((const char*)p,(streamsize)n);need((bool)out,"failed to write CSR model");}
static void second_pass_check(const string& path,const da_file& original){
	FILE *fp=fopen(path.c_str(),"rb");need(fp!=nullptr,"failed to reopen source DA file");
	try{
		char magic[8];read_bytes(fp,magic,8,"failed second DA magic");need(memcmp(magic,"DA2E2I32",8)==0,"second DA magic mismatch"); int32_t version=read_one<int32_t>(fp,"failed second version");need(version==1,"second DA version mismatch");
		for(int i=0;i<4;++i)(void)read_one<int32_t>(fp,"failed second header");
		int32_t bs=read_one<int32_t>(fp,"failed second base size");need(bs==(int32_t)original.base.size(),"second base size mismatch"); vector<int32_t> base((size_t)bs);read_bytes(fp,base.data(),(size_t)bs*4,"failed second base");need(base==original.base,"second base mismatch");
		int32_t cs=read_one<int32_t>(fp,"failed second check size");need(cs==(int32_t)original.check.size(),"second check size mismatch");vector<int32_t> check((size_t)cs);read_bytes(fp,check.data(),(size_t)cs*4,"failed second check");need(check==original.check,"second check mismatch");
		int32_t es=read_one<int32_t>(fp,"failed second erased size");need(es>=0,"invalid second erased size");if(es)skip_bytes(fp,(uint64_t)es*4);
		int32_t vs=read_one<int32_t>(fp,"failed second value size");need(vs==(int32_t)original.values.size(),"second value size mismatch");
		for(int32_t i=0;i<vs;++i){const auto& x=original.values[(size_t)i];int32_t n=read_one<int32_t>(fp,"second restaurant n"),t=read_one<int32_t>(fp,"second restaurant table");int64_t c=read_one<int64_t>(fp,"second restaurant customer");int32_t s=read_one<int32_t>(fp,"second restaurant stop"),p=read_one<int32_t>(fp,"second restaurant pass"),z=read_one<int32_t>(fp,"second item count");need(n==x.n&&t==x.tables&&c==x.customer&&s==x.stop&&p==x.pass&&z==(int32_t)x.items.size(),"restaurant reread mismatch");for(int32_t j=0;j<z;++j){uint32_t key=read_one<uint32_t>(fp,"second key");int32_t an=read_one<int32_t>(fp,"second item n");int64_t ac=read_one<int64_t>(fp,"second item customer");int32_t at=read_one<int32_t>(fp,"second item tables");const auto& a=x.items[(size_t)j];need(key==a.key&&an==a.n&&ac==a.customer&&at==a.tables,"restaurant item reread mismatch");skip_bytes(fp,(uint64_t)at*4);}}
		int32_t cid=read_one<int32_t>(fp,"second code id"),codes=read_one<int32_t>(fp,"second code count");need(cid==(int32_t)original.code_to_raw.size()&&codes>=0,"second code table mismatch");vector<uint32_t> inverse((size_t)cid,0);for(int32_t i=0;i<codes;++i){uint32_t raw=read_one<uint32_t>(fp,"second code key");int32_t id=read_one<int32_t>(fp,"second code value");need(id>=1&&id<cid,"second code id invalid");if(id>=2)inverse[(size_t)id]=raw;}need(inverse==original.code_to_raw,"second code mapping mismatch");need(fgetc(fp)==EOF,"second read has trailing data");fclose(fp);
	}catch(...){fclose(fp);throw;}
}

int main(int argc,char **argv){
	if(argc!=3){cerr<<"usage: usbd_pack <input.model> <output.model>\nGenerates <output.model> and <output.model>.lm; pass <output.model> to usbd_infer --model."<<endl;return 1;}
	auto started=chrono::steady_clock::now();
	try{
		string input=argv[1],output=argv[2],lm_path=input+".lm",nz_path=lm_path+".nz";
		auto ends_with=[](const string& s,const string& suffix){return s.size()>=suffix.size()&&s.compare(s.size()-suffix.size(),suffix.size(),suffix)==0;};need(!ends_with(output,".lm"),"output path must not already end in .lm (it is appended automatically)");need(!ends_with(input,".lm")&&!ends_with(input,".lm.nz"),"input path must not end in .lm or .lm.nz");
		namespace fs=std::filesystem;vector<fs::path> ins{input,lm_path,nz_path},outs{output,output+".lm"};for(auto&a:ins)for(auto&b:outs){error_code ec1,ec2;fs::path aa=fs::absolute(a,ec1).lexically_normal(),bb=fs::absolute(b,ec2).lexically_normal();need(!ec1&&!ec2,"failed to normalize pack paths");bool same=aa==bb;struct stat sa,sb;if(stat(a.c_str(),&sa)==0&&stat(b.c_str(),&sb)==0&&sa.st_dev==sb.st_dev&&sa.st_ino==sb.st_ino)same=true;need(!same,"input and output paths refer to the same file");}
		ifstream source(input,ios::binary);need((bool)source,"failed to open source model");staged_file model_out(output);ofstream wrapper(model_out.tmp,ios::binary|ios::trunc);need((bool)wrapper,"failed to open wrapper output");wrapper<<source.rdbuf();wrapper.close();need((bool)wrapper,"failed to copy source model wrapper");
		FILE *hp=fopen(lm_path.c_str(),"rb");need(hp!=nullptr,"failed to open source HPYLM");
		(void)read_one<int32_t>(hp,"failed to read order");int32_t V=read_one<int32_t>(hp,"failed to read vocab");need(V>0,"invalid vocabulary size");int32_t ds=read_one<int32_t>(hp,"failed to read discount size");need(ds>=0,"invalid discount size");vector<double> discount((size_t)ds);read_bytes(hp,discount.data(),(size_t)ds*sizeof(double),"failed to read discounts");int32_t ss=read_one<int32_t>(hp,"failed to read strength size");need(ss>=0,"invalid strength size");vector<double> strength((size_t)ss);read_bytes(hp,strength.data(),(size_t)ss*sizeof(double),"failed to read strengths");fclose(hp);
		da_file d=read_da(nz_path);
		vector<int32_t> parent_of(d.check.size(),-1);for(size_t i=1;i<d.check.size();++i)if(d.check[i]>=0)parent_of[i]=d.check[i];
		vector<uint32_t> counts(d.check.size(),0);for(size_t i=1;i<parent_of.size();++i)if(parent_of[i]>=0){need((size_t)parent_of[i]<counts.size(),"DA parent out of range");++counts[(size_t)parent_of[i]];}
		vector<uint32_t> offsets(counts.size()+1,0);for(size_t i=0;i<counts.size();++i)offsets[i+1]=offsets[i]+counts[i];vector<int32_t> children(offsets.back());vector<uint32_t> cursor(offsets.begin(),offsets.end()-1);for(size_t i=1;i<parent_of.size();++i)if(parent_of[i]>=0)children[cursor[(size_t)parent_of[i]]++]=(int32_t)i;
		unordered_map<uint32_t,uint64_t> freq;freq.reserve(32768);auto count_raw=[&](uint32_t raw){++freq[raw];};
		csr_trie trie;vector<int32_t> physical(1,0);vector<uint32_t> depth(1,0);trie.sym.push_back(0);trie.first_child.push_back(1);
		for(size_t i=0;i<physical.size();++i){int32_t node=physical[i];int32_t rid=terminal_value(d,node);if(rid>=0){need((size_t)rid<d.values.size(),"DA terminal value out of range");const auto& r=d.values[(size_t)rid];if(r.n>=0){need((size_t)r.n<discount.size()&&(size_t)r.n<strength.size(),"restaurant depth exceeds HPYLM hyperparameters");for(const auto& a:r.items)count_raw(a.key);}}
			auto edges=logical_children(d,node,offsets,children);for(const auto& e:edges)count_raw(e.raw);sort(edges.begin(),edges.end(),[](const auto&a,const auto&b){return a.raw<b.raw;});
			vector<pair<uint32_t,int32_t> > ordered;ordered.reserve(edges.size());for(const auto& e:edges)ordered.emplace_back(e.raw,e.target);
			for(const auto& e:ordered){need(physical.size()<UINT32_MAX,"CSR trie exceeds uint32_t");physical.push_back(e.second);depth.push_back(depth[i]+1);trie.sym.push_back(0);}
			trie.first_child.push_back((uint32_t)physical.size());
		}
		vector<pair<uint32_t,uint64_t> > frequencies;frequencies.reserve(freq.size());for(const auto& x:freq)frequencies.push_back(x);dense_id_table ids;ids.build(frequencies);
		physical.assign(1,0);trie.first_child.assign(1,1);trie.sym.assign(1,0);
		for(size_t i=0;i<physical.size();++i){auto edges=logical_children(d,physical[i],offsets,children);sort(edges.begin(),edges.end(),[&](const auto&a,const auto&b){return ids.dense(a.raw)<ids.dense(b.raw);});for(const auto&e:edges){need(ids.dense(e.raw)!=dense_id_table::missing,"missing dense edge rank");need(physical.size()<UINT32_MAX,"CSR trie exceeds uint32_t");physical.push_back(e.target);trie.sym.push_back(ids.dense(e.raw));}trie.first_child.push_back((uint32_t)physical.size());}
		vector<uint32_t> bfs_first=move(trie.first_child);vector<uint16_t> bfs_sym=move(trie.sym);trie.allocate(physical.size());trie.first_child=move(bfs_first);trie.sym=move(bfs_sym);
		for(size_t i=0;i<physical.size();++i){int32_t rid=terminal_value(d,physical[i]);if(rid>=0&&d.values[(size_t)rid].n>=0)trie.set_terminal((uint32_t)i);}
		trie.build_rank();trie.validate();
		uint32_t terminal_count=trie.rank_dir.back();uint32_t levels=depth.empty()?0:*max_element(depth.begin(),depth.end())+1;vector<vector<npb::csr_record>> records(levels);for(size_t i=0;i<physical.size();++i)if(trie.terminal((uint32_t)i)){int32_t rid=terminal_value(d,physical[i]);const auto&r=d.values[(size_t)rid];need((uint32_t)r.n==depth[i],"terminal restaurant depth mismatch");npb::csr_record p;p.a=strength[(size_t)r.n]+discount[(size_t)r.n]*r.tables;p.d=strength[(size_t)r.n]+r.customer;for(const auto&a:r.items){uint16_t rank=ids.dense(a.key);need(rank!=dense_id_table::missing,"missing dense item rank");p.items.push_back({rank,(double)a.customer-discount[(size_t)r.n]*a.tables});}sort(p.items.begin(),p.items.end(),[](const auto&a,const auto&b){return a.rank<b.rank;});records[depth[i]].push_back(move(p));}
		second_pass_check(nz_path,d);
		uint64_t mismatches=0;vector<int32_t> phys_to_check=physical;
		for(size_t i=0;i<physical.size();++i){int32_t node=phys_to_check[i];auto edges=logical_children(d,node,offsets,children);sort(edges.begin(),edges.end(),[&](const auto&a,const auto&b){return ids.dense(a.raw)<ids.dense(b.raw);});uint32_t lo=trie.first_child[i],hi=trie.first_child[i+1];if(edges.size()!=hi-lo){++mismatches;continue;}for(size_t j=0;j<edges.size();++j){uint32_t child=lo+(uint32_t)j;if(ids.rank_to_raw[trie.sym[child]]!=edges[j].raw||physical[child]!=edges[j].target)++mismatches;}}
		if(mismatches){cerr<<"self_validation_mismatches="<<mismatches<<endl;throw "CSR trie self-validation failed";}
		vector<npb::csr_payload> packed(levels);vector<uint32_t> level_offset((size_t)levels+1,0);for(size_t l=0;l<levels;++l){packed[l].encode(records[l]);need(records[l].size()<=UINT32_MAX-level_offset[l],"CSR payload count overflow");level_offset[l+1]=level_offset[l]+(uint32_t)records[l].size();}need(level_offset.back()==terminal_count,"CSR level payload count mismatch");
		string csr_output=output+".lm";staged_file csr_out(csr_output);ofstream out(csr_out.tmp,ios::binary|ios::trunc);need((bool)out,"failed to open CSR output");const char magic[8]={'N','P','B','C','S','R','A','1'};uint32_t version=4,M=(uint32_t)ids.rank_to_raw.size(),N=(uint32_t)trie.size(),P=terminal_count;write_exact(out,magic,8);write_one(out,version);write_one(out,(uint32_t)V);write_one(out,M);write_one(out,N);write_one(out,P);write_exact(out,ids.rank_to_raw.data(),(size_t)M*4);write_exact(out,trie.first_child.data(),((size_t)N+1)*4);write_exact(out,trie.sym.data(),(size_t)N*2);uint32_t words=(uint32_t)trie.has_terminal.size();write_one(out,words);write_exact(out,trie.has_terminal.data(),(size_t)words*8);write_exact(out,trie.rank_dir.data(),trie.rank_dir.size()*4);write_one(out,levels);write_exact(out,level_offset.data(),level_offset.size()*4);for(const auto&p:packed)p.write(out);out.close();need((bool)out,"failed to finalize CSR output");
		ifstream back(csr_out.tmp,ios::binary);need((bool)back,"failed to reopen temporary CSR model");back.seekg(8+5*4+(streamoff)M*4+((streamoff)N+1)*4+(streamoff)N*2);uint32_t check_words;back.read((char*)&check_words,4);back.seekg((streamoff)check_words*8+((streamoff)check_words+1)*4,ios::cur);uint32_t check_levels;back.read((char*)&check_levels,4);vector<uint32_t> check_offsets((size_t)check_levels+1);back.read((char*)check_offsets.data(),(streamsize)check_offsets.size()*4);need(check_levels==levels&&check_offsets==level_offset,"CSR saved level offsets mismatch");vector<npb::csr_payload> decoded(levels);for(auto&x:decoded)x.read(back);need((bool)back,"failed reading saved CSR payload");for(size_t l=0;l<levels;++l)for(size_t j=0;j<records[l].size();++j){auto ad=decoded[l].ad(j);need(npb::double_bits(ad.first)==npb::double_bits(records[l][j].a)&&npb::double_bits(ad.second)==npb::double_bits(records[l][j].d),"saved CSR AD mismatch");auto got=decoded[l].decode_items(j);need(got.size()==records[l][j].items.size(),"saved CSR item count mismatch");for(size_t k=0;k<got.size();++k){need(got[k].rank==records[l][j].items[k].rank&&npb::double_bits(got[k].value)==npb::double_bits(records[l][j].items[k].value),"saved CSR item mismatch");auto found=decoded[l].find(j,got[k].rank);need(found.found&&npb::double_bits(found.value)==npb::double_bits(got[k].value),"saved CSR registered rank search mismatch");}vector<uint16_t> probes;if(!records[l][j].items.empty()){uint16_t first=records[l][j].items.front().rank,last=records[l][j].items.back().rank;if(first)probes.push_back(first-1);if(last+1<ids.rank_to_raw.size())probes.push_back(last+1);for(size_t k=1;k<records[l][j].items.size()&&probes.size()<6;++k)if(records[l][j].items[k].rank>records[l][j].items[k-1].rank+1)probes.push_back(records[l][j].items[k-1].rank+1);}for(auto rank:probes)need(!decoded[l].find(j,rank).found,"saved CSR missing rank search mismatch");}
		back.close();need(csr_out.publish()&&model_out.publish(),"failed to publish CSR output");
		struct rusage usage;getrusage(RUSAGE_SELF,&usage);auto elapsed=chrono::duration<double>(chrono::steady_clock::now()-started).count();cerr<<"csr_nodes="<<N<<" terminals="<<P<<" dense_ids="<<M<<" self_validation_mismatches=0 wrapper="<<output<<" payload="<<csr_output<<" elapsed_seconds="<<elapsed<<" peak_rss_kb="<<usage.ru_maxrss<<endl;
		if(N>1){auto root_edges=logical_children(d,0,offsets,children);sort(root_edges.begin(),root_edges.end(),[](const auto&a,const auto&b){return a.code<b.code;});cerr<<"root_one_byte_raw_after_reserved=";size_t shown=0;for(const auto&e:root_edges)if(e.code>=5&&e.code<128&&shown<10){cerr<<(shown==0?"":" ,")<<e.raw;++shown;}cerr<<endl;}
	}catch(const char*e){cerr<<e<<endl;return 1;}catch(const exception&e){cerr<<e.what()<<endl;return 1;}
	return 0;
}
