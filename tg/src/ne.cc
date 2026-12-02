#include"nnpylm.h"
#include"nphsmm.h"
#include"npylm.h"
#include"phsmm.h"
#include"ihmm.h"
#include"rd.h"
#include"util.h"
#include"cio.h"
#include"chunktype.h"
#include<getopt.h>
#ifdef _OPENMP
#include<omp.h>
#endif

#define check(opt,arg) (strcmp(opt,arg) == 0)
#define PBSTR "||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||"
#define PBWIDTH 60
#define NNPYLM_EPOCH 20

using namespace std;
using namespace npbnlp;

static int n = 1;
static int kn = 2;
static int m = 3;
static int l = 20;
static int k = 10;
static int K = 50;
static int threads = 4;
static int epoch = 500;
static int pre_epoch = 20;
static int snap = 5;
static int dmp = 0;
static int ckpt = 0;
static int tokenized = 0;
static double a = 1;
static double b = 5;
static double dur_mu = 0.5;
static double dur_kappa = 2.0;
static double dur_r = 0.0;
static int init_epoch = NNPYLM_EPOCH;
static double floor_h = log(1e-4);
static bool floor_set = false;
static double word_floor_h = log(1e-12);
static bool word_floor_set = false;
static int max_chunk = 0;
static string prefix("nphsmm");
static string pretrain;
static string train;
static string test;
static string model("nphsmm.model");
static string cdic("ne.dic");
static string tokenizer("phsmm.model");
static string wdic("ma.dic");

static unordered_map<string, int> pos_index;
static int pos_id = 1;
static unordered_map<string, int> label_index;
static int label_id = 2;

void progress(const char *s, int i, double pct) {
	int val = (int) (pct * 100);
	int lpad = (int) (pct * PBWIDTH);
	int rpad = PBWIDTH - lpad;
	printf("\r%s %4d %3d%% [%.*s%*s]", s, i, val, lpad, PBSTR, rpad, "");
	fflush(stdout);
}

void usage(int argc, char **argv) {
	cout << "[Usage]" << *argv << " [options]\n";
	cout << "[example]\n";
	cout << *argv << " --train file --tokenizer phsmm.model --wdic ma.dic --model file_to_save --cdic chunk.dic\n";
	cout << *argv << " --parse file --tokenizer phsmm.model --wdic ma.dic --model modelfile --cdic chunk.dic\n";
	cout << "[options]\n";
	cout << "-n, --chunk_order=int(chunk emission order, default 1)\n";
	cout << "--class_order=int(class transition order, default 2)\n";
	cout << "-m, --word_order=int(default 3)\n";
	cout << "-l, --letter_order=int(default 20)\n";
	cout << "-k, --class=int(default 50)\n";
	cout << "-e, --epoch=int(default 500)\n";
	cout << "-t, --threads=int(default 4)\n";
	cout << "--ckpt=int(snapshot interval, default 0)\n";
	cout << "--tokenized=bool(default 0)\n";
	cout << "-a double(default 1), parameter of beta distribution for slice" << endl;
	cout << "-b double(default 5), parameter of beta distribution for slice" << endl;
	cout << "--dur_mu=double(default 0.5)\n";
	cout << "--dur_kappa=double(default 2.0)\n";
	cout << "--dur_r=double(default 0.0)\n";
	cout << "--max_chunk=int(default 0)\n";
	cout << "--init_epoch=int(nnpylm initialization epoch, default 20)\n";
	cout << "--floor=double(default 1e-4)\n";
	cout << "--word_floor=double(default 1e-12)\n";
	cout << "--pretrain=file(use as pretraining dataset in training\n";
	exit(1);
}

int read_long_param(const char *opt, const char *arg) {
	if (check(opt, "train")) {
		train = arg;
	} else if (check(opt, "pretrain")) {
		pretrain = arg;
	} else if (check(opt, "prefix")) {
		prefix = arg;
	} else if (check(opt, "parse")) {
		test = arg;
	} else if (check(opt, "model")) {
		model = arg;
	} else if (check(opt, "wdic")) {
		wdic = arg;
	} else if (check(opt, "cdic")) {
		cdic = arg;
	} else if (check(opt, "tokenizer")) {
		tokenizer = arg;
	} else if (check(opt, "chunk_order")) {
		n = atoi(arg);
	} else if (check(opt, "class_order")) {
		kn = atoi(arg);
	} else if (check(opt, "word_order")) {
		m = atoi(arg);
	} else if (check(opt, "letter_order")) {
		l = atoi(arg);
	} else if (check(opt, "class")) {
		K = atoi(arg);
		k = min(k, K);
	} else if (check(opt, "epoch")) {
		epoch = atoi(arg);
	} else if (check(opt, "threads")) {
		threads = atoi(arg);
	} else if (check(opt, "dump")) {
		dmp = atoi(arg);
	} else if (check(opt, "ckpt")) {
		ckpt = atoi(arg);
	} else if (check(opt, "dur_mu")) {
		dur_mu = atof(arg);
	} else if (check(opt, "dur_kappa")) {
		dur_kappa = atof(arg);
	} else if (check(opt, "dur_r")) {
		dur_r = atof(arg);
	} else if (check(opt, "max_chunk")) {
		max_chunk = atoi(arg);
	} else if (check(opt, "init_epoch")) {
		init_epoch = atoi(arg);
	} else if (check(opt, "word_floor")) {
		double fl = atof(arg);
		if (fl <= 0)
			throw "invalid --word_floor";
		word_floor_h = log(fl);
		word_floor_set = true;
	} else if (check(opt, "floor")) {
		double fl = atof(arg);
		if (fl <= 0)
			throw "invalid --floor";
		floor_h = log(fl);
		floor_set = true;
	} else {
		return 1;
	}
	return 1;
}

int read_param(int argc, char **argv) {
	if (argc < 2) {
		usage(argc, argv);
		return 1;
	}
	int c;
	while (1) {
		static struct option long_options[] =
		{
			{"train", required_argument, 0, 0},
			{"parse", required_argument, 0, 0},
			{"pretrain", required_argument, 0, 0},
			{"prefix", required_argument, 0, 0},
			{"cdic", required_argument, 0, 0},
			{"wdic", required_argument, 0, 0},
			{"model", required_argument, 0, 0},
			{"tokenizer", required_argument, 0,0},
			{"chunk_order", required_argument, 0, 0},
			{"class_order", required_argument, 0, 0},
			{"word_order", required_argument, 0, 0},
			{"letter_order", required_argument, 0, 0},
			{"class", required_argument, 0, 0},
			{"epoch", required_argument, 0, 0},
			{"threads", required_argument, 0, 0},
			{"dump", required_argument, 0, 0},
			{"ckpt", required_argument, 0, 0},
			{"tokenized", no_argument, &tokenized, 1},
			{"dur_mu", required_argument, 0, 0},
			{"dur_kappa", required_argument, 0, 0},
			{"dur_r", required_argument, 0, 0},
			{"max_chunk", required_argument, 0, 0},
			{"init_epoch", required_argument, 0, 0},
			{"floor", required_argument, 0, 0},
			{"word_floor", required_argument, 0, 0},
			{0, 0, 0, 0}
		};
		int option_index = 0;
		c = getopt_long(argc, argv, "n:m:l:k:e:t:a:b:", long_options, &option_index);
		if (c == -1)
			break;
		switch (c) {
			case 0:
				if (long_options[option_index].flag != 0)
					break;
				read_long_param(long_options[option_index].name, optarg);
				break;
			case 'n':
				n = atoi(optarg);
				break;
			case 'm':
				m = atoi(optarg);
				break;
			case 'l':
				l = atoi(optarg);
				break;
			case 'k':
				K = atoi(optarg);
				k = min(k, K);
				break;
			case 'e':
				epoch = atoi(optarg);
				break;
			case 't':
				threads = atoi(optarg);
				break;
			case 'a':
				a = atof(optarg);
				break;
			case 'b':
				b = atof(optarg);
				break;
			case '?':
			default:
				usage(argc, argv);
		}
	}
	if (optind < argc) {
		cerr << "non-option ARGV-elements: ";
		while (optind < argc) {
			cerr << argv[optind++] << " ";
		}
		cerr << endl;
		usage(argc, argv);
		return 1;
	}
	return 0;
}

void dump(nsentence& s) {
	for (auto i = 0; i < s.size(); ++i)
		cout << s.ch(i) << endl;
	cout << endl;
}

int tokenize(io& f, vector<sentence>& c) {
	shared_ptr<wid> d = wid::create();
	d->load(wdic.c_str());
	//npylm lm;
	phsmm lm;
	lm.load(tokenizer.c_str());
	c.resize(f.head.size()-1);
#ifdef _OPENMP
	threads = min(omp_get_max_threads(), threads);
	omp_set_num_threads(threads);
#pragma omp parallel for ordered schedule(dynamic)
#endif
	for (auto i = 0; i < (int)f.head.size()-1; ++i) {
		c[i] = lm.parse(f, i);
#ifdef _OPENMP
#pragma omp ordered
#endif
		progress("tokenizing",i,(double)(i+1)/(f.head.size()-1));
	}
	// indexing
	for (auto s = c.begin(); s != c.end(); ++s) {
		for (auto j = 0; j < s->size(); ++j) {
			word& w = s->wd(j);
			if (w.id == 1) {
				w.id = d->index(w);
			}
		}
	}
	int rpad = 2*PBWIDTH;
	printf("\r%*s", rpad,"");
	d->save(wdic.c_str());
	return 0;
}

int nphsmm_pretrain(nphsmm& lm, vector<nsentence>& corpus) {
	int n = corpus.size();
	for (auto i = 0; i < pre_epoch; ++i) {
		vector<int> rd(n, 0);
		rd::shuffle(rd.data(), n);
		for (auto j = 0; j < n; ++j) {
			if (i > 0)
				lm.remove(corpus[rd[j]]);
			lm.add(corpus[rd[j]]);
		}
		lm.estimate(20);
		progress("pretrain nphsmm", i, (double)(i+1)/pre_epoch);
	}
	int rpad = 2*PBWIDTH;
	printf("\r%*s", rpad,"");
	return 0;
}

int nnpy_pretrain(nnpylm& lm, vector<nsentence>& corpus) {
	// pretraining
	int n = corpus.size();
	for (auto i = 0; i < pre_epoch; ++i) {
		vector<int> rd(n, 0);
		rd::shuffle(rd.data(), n);
		for (auto j = 0; j < n; ++j) {
			if (i > 0)
				lm.remove(corpus[rd[j]]);
			lm.add(corpus[rd[j]]);
		}
		lm.estimate(20);
		progress("pretrain nnpylm", i, (double)(i+1)/pre_epoch);
	}
	int rpad = 2*PBWIDTH;
	printf("\r%*s", rpad,"");
	return 0;
}

int init(nio& f, vector<nsentence>& corpus, vector<nsentence>& supervised) {
	nnpylm chunker(n, m, l);
	chunker.set_h(floor_h, word_floor_h);
	chunker.set_duration_prior(dur_mu, dur_kappa, dur_r);
	chunker.set_max_chunk(max_chunk);
	if (corpus.size() < f.head.size()-1) {
		corpus.resize(f.head.size()-1);
	}
	if (!supervised.empty())
		nnpy_pretrain(chunker, supervised);
#ifdef _OPENMP
	omp_set_num_threads(threads);
#endif
	for (int i = 0; i < init_epoch; ++i) {
		int rd[corpus.size()] = {0};
		rd::shuffle(rd, corpus.size());
		int j = 0;
		while (j < (int)corpus.size()) {
			if (i > 0) {
				for (auto t = 0; t < threads; ++t) {
					if (j+t < (int)corpus.size())
						chunker.remove(corpus[rd[j+t]]);
				}
			}
#ifdef _OPENMP
#pragma omp parallel
			{
				if (i > 0) {
					auto t = omp_get_thread_num();
					if (j+t < (int)corpus.size()) {
						try {
							nsentence s  = chunker.sample(f, rd[j+t]);
							corpus[rd[j+t]] = s;
						} catch (const char *ex) {
							cerr << ex << endl;
						}
					}
				}
			}
#else
			if (i > 0) {
				for (auto t = 0; t < threads; ++t) {
					if (j+t < (int)corpus.size()) {
						try {
							nsentence s = chunker.sample(f, rd[j+t]);
							corpus[rd[j+t]] = s;
						} catch (const char *ex) {
							cerr << ex << endl;
						}
					}
				}
			}
#endif
			for (auto t = 0; t < threads; ++t) {
				if (j+t < (int)corpus.size()) {
					chunker.add(corpus[rd[j+t]]);
				}
			}
			j += threads;
#ifdef _OPENMP
#pragma omp ordered
#endif
			progress("init", i, (double)(i+1)/init_epoch);
		}
		chunker.estimate(20);
		/*
		   if (i)
		   chunker.poisson_correction(5000);
		   */
	}
	int rpad = 2*PBWIDTH;
	printf("\r%*s", rpad, "");
	/*
	   shared_ptr<cid> d = cid::create();
	   d->save(cdic.c_str());
	   */
	return 0;
}

int snapshot(nphsmm& model, int iter) {
	char mfile[512] = {};
	char dfile[512] = {};
	sprintf(mfile, "%s_iter%03d.model", prefix.c_str(), iter);
	sprintf(dfile, "%s_iter%03d.dic", prefix.c_str(), iter);
	model.save(mfile);
	shared_ptr<cid> d = cid::create();
	d->save(dfile);
	return 0;
}

int mcmc(nio& f, vector<nsentence>& corpus, vector<nsentence>& supervised) {
	nphsmm lm(kn, n, m, l, k);
	lm.set_h(floor_h, word_floor_h);
	lm.set_k(K);
	lm.set_duration_prior(dur_mu, dur_kappa, dur_r);
	lm.set_max_chunk(max_chunk);
	lm.slice(a, b);
	if (!supervised.empty())
		nphsmm_pretrain(lm, supervised);
#ifdef _OPENMP
	omp_set_num_threads(threads);
#endif
	//shared_ptr<cid> d = cid::create();
	//d->load(cdic.c_str());
	vector<int> rid(corpus.size(), 0);
	//int rid[corpus.size()] = {0};
	/*
	rd::shuffle(rid.data(), corpus.size());
	for (auto i = 0; i < (int)corpus.size(); ++i)
		lm.init(corpus[rid[i]]);
	lm.estimate(20);
	*/
	//lm.poisson_correction(100);
	for (auto i = 0; i < epoch; ++i) {
		vector<int> rd(corpus.size(), 0);
		//int rd[corpus.size()] = {0};
		rd::shuffle(rd.data(), corpus.size());
		int j = 0;
		while (j < (int)corpus.size()) {
			if (i > 0)
				for (auto t = 0; t < threads; ++t) {
					if (j+t < (int)corpus.size())
						lm.remove(corpus[rd[j+t]]);
				}
#ifdef _OPENMP
#pragma omp parallel
			{
				auto t = omp_get_thread_num();
				if (j+t < (int)corpus.size()) {
					try {
						nsentence s = lm.sample(f, rd[j+t], &corpus[rd[j+t]]);
						corpus[rd[j+t]] = s;
					} catch (const char *ex) {
						cerr << ex << endl;
					}
				}
			}
#else
			for (auto t = 0; t < threads; ++t) {
				if (j+t < (int)corpus.size()) {
					try {
						nsentence s = lm.sample(f, rd[j+t], &corpus[rd[j+t]]);
						corpus[rd[j+t]] = s;
					} catch (const char *ex) {
						cerr << ex << endl;
					}
				}
			}
#endif
			for (auto t = 0; t < threads; ++t) {
				if (j+t < (int)corpus.size()) {
					lm.add(corpus[rd[j+t]]);
				}
			}
			j += threads;
#ifdef _OPENMP
#pragma omp ordered
#endif
			progress("epoch",i, (double)(j+1)/corpus.size());
		}
		lm.estimate(20);
		//lm.poisson_correction(5000);
		if (dmp && (i+1)%dmp == 0) {
			cout << endl;
			for (auto s = corpus.begin(); s != corpus.end(); ++s)
				dump(*s);
		}
		if (ckpt > 0 && (i+1)%ckpt == 0) {
			try {
				char epoch_suffix[16];
				snprintf(epoch_suffix, sizeof(epoch_suffix), ".ep%03d", i+1);
				string snapshot_model = model + epoch_suffix;
				string snapshot_cdic = cdic + epoch_suffix;
				string snapshot_model_tmp = snapshot_model + ".tmp";
				string snapshot_cdic_tmp = snapshot_cdic + ".tmp";
				lm.save(snapshot_model_tmp.c_str());
				if (rename(snapshot_model_tmp.c_str(), snapshot_model.c_str()) != 0)
					throw "failed to rename model snapshot";
				shared_ptr<cid> d = cid::create();
				d->save(snapshot_cdic_tmp.c_str());
				if (rename(snapshot_cdic_tmp.c_str(), snapshot_cdic.c_str()) != 0)
					throw "failed to rename dictionary snapshot";
				cerr << "snapshot at epoch " << i+1 << ": " << snapshot_model << endl;
			} catch (const char *ex) {
				cerr << ex << endl;
			}
		}
	}
	cout << endl;
	lm.save(model.c_str());
	shared_ptr<cid> d = cid::create();
	d->save(cdic.c_str());
	return 0;
}

int parse(nio& f) {
	shared_ptr<cid> d = cid::create();
	d->load(cdic.c_str());
	nphsmm lm(kn, n, m, l, k);
	try {
		lm.load(model.c_str());
		if (floor_set || word_floor_set)
			lm.set_h(floor_h, word_floor_h);
	} catch (const char *ex) {
		throw ex;
	}
#ifdef _OPENMP
	omp_set_num_threads(threads);
#pragma omp parallel for ordered schedule(dynamic)
#endif
	for (auto i = 0; i < (int)f.head.size()-1; ++i) {
		nsentence s = lm.parse(f, i);
#ifdef _OPENMP
#pragma omp ordered
#endif
		dump(s);
	}
	return 0;
}

// BIO -> the segmentation nphsmm samples over. The chunks must TILE the
// sentence: add() and remove() walk the class context by chunk position and read
// the emission context out of the neighbouring chunks, so a sequence that covers
// only the NE spans describes a different sentence than the one it was cut from.
// Every O token therefore becomes its own length-1 chunk of class 1, and the NE
// classes start at 2 (label_id). nphsmm has no O class of its own -- class 1 is
// the one this gives it.
int chunking(vector<vector<word> >& supervised, vector<vector<string> >& labels, vector<nsentence>& corpus) {
	for (auto i = 0; i < (int)supervised.size(); ++i) {
		if (supervised[i].empty())
			continue;
		nsentence s;
		int n = (int)supervised[i].size();
		int j = 0;
		while (j < n) {
			string& label = labels[i][j];
			if (label.size() > 2 && label[0] == 'B') {
				string ne(label, 2, string::npos);
				if (label_index.find(ne) == label_index.end())
					label_index[ne] = label_id++;
				int e = j;
				while (e+1 < n && labels[i][e+1].size() > 2 && labels[i][e+1][0] == 'I')
					++e;
				chunk c(supervised[i], j, e-j+1);
				c.k = label_index[ne];
				c.type = chunktype::get(c);
				s.c.emplace_back(c);
				j = e+1;
			} else {
				chunk c(supervised[i], j, 1);
				c.k = 1; // O
				c.type = chunktype::get(c);
				s.c.emplace_back(c);
				++j;
			}
		}
		s.n.resize(s.c.size()+1, 0);
		corpus.emplace_back(s);
	}
	return 0;
}
int load_label(cio& file, vector<vector<word> >& corpus, vector<vector<string> >& labels) {
	int size = file.chunk->size();
	shared_ptr<wid> dic = wid::create();
	for (auto i = 0; i < size; ++i) {
		io& f = (*file.chunk)[i];
		vector<word> s;
		vector<string> lb;
		for (auto j = 0; j < (int)f.head.size()-1; ++j) {
			int head = f.head[j];
			int tail = f.head[j+1];
			word w(*f.raw);
			w.head = head;
			int p = util::find(9, *f.raw, head, tail);
			w.len = p - head;
			w.id = dic->index(w);
			int y = util::find(9, *f.raw, p+1, tail);
			string pos;
			for (auto k = p+1; k < y; ++k) {
				char buf[5] = {0};
				io::i2c((*f.raw)[k], buf);
				pos += buf;
			}
			if (pos_index.find(pos) == pos_index.end()) {
				pos_index[pos] = pos_id++;
			}
			w.pos = pos_index[pos];
			w.m.resize(w.len+1, 0);
			s.emplace_back(w);
			int l = util::find(9, *f.raw, y+1, tail);
			string pron;
			for (auto k = y+1; k < l; ++k) {
				char buf[5] = {0};
				io::i2c((*f.raw)[k], buf);
				pron += buf;
			}
			string label;
			for (auto k = l+1; k < tail; ++k) {
				char buf[5] = {0};
				io::i2c((*f.raw)[k], buf);
				label += buf;
			}
			//if (label[0] == 'O') {
			//	lb.emplace_back(pos);
			//} else {
				lb.emplace_back(label);
			//}
		}
		corpus.emplace_back(s);
		labels.emplace_back(lb);
	}
	return 0;
}

int init_corpus(nio& f, vector<nsentence>& corpus) {
	for (auto i = 0; i < (int)f.head.size()-1; ++i) {
		nsentence s;
		chunk c(*f.raw, f.head[i], f.head[i+1]-f.head[i]);
		c.k = 1;
		c.type = chunktype::get(c);
		s.c.emplace_back(c);
		s.n.resize(s.c.size()+1, 0);
		corpus.emplace_back(s);
	}
	return 0;
}

int main(int argc, char **argv) {
	try {
		read_param(argc, argv);
		if (!train.empty()) {
			io g(train.c_str());
			// tokenize() loads wdic into the wid singleton, which overwrites the
			// next id and reinserts the saved words at their saved ids. Indexing
			// the labelled words before that handed them ids the load then gave
			// to unrelated words, so the supervised chunks trained the class
			// emissions against aliased word ids. Tokenize first, index the
			// labelled words into the loaded dictionary, then re-save it so
			// parse resolves the same surfaces to the same ids.
			vector<sentence> ws;
			tokenize(g, ws);
			nio f(ws);
			cio *p = NULL;
			vector<vector<word> > words;
			vector<vector<string> > labels;
			if (!pretrain.empty()) {
				p = new cio(pretrain.c_str());
				load_label(*p, words, labels);
				shared_ptr<wid> d = wid::create();
				d->save(wdic.c_str());
			}
			vector<nsentence> supervised;
			chunking(words, labels, supervised);
			// -k sets the cap K and leaves the initial class count at its
			// default (k = min(k, K)), so the count can come out too small for
			// what the corpus actually uses. Two things constrain it:
			//   class 1 is the O class -- init_corpus() and chunking() both
			//   assign it, and _chunk / _word / _letter hold _k+1 entries, so
			//   addressing index 1 needs k >= 1 whatever -k asked for;
			//   a labelled set needs one class per NE type, ids running up to
			//   label_id-1.
			// label_id starts at 2, so asking for it unconditionally would claim
			// labelled types that were never read.
			int least = label_index.empty() ? 1 : label_id;
			if (least > k) {
				cerr << "[nphsmm] raising the class count to " << least
					<< (label_index.empty() ? ": class 1 is the O class"
								: " to cover the labelled NE types") << endl;
				k = least;
				if (K < k)
					K = k;
			}
			vector<nsentence> corpus;
			init_corpus(f, corpus);
			//vector<nsentence> corpus(f.head.size()-1);
			//init(f, corpus, supervised);
			mcmc(f, corpus, supervised);
			delete p;
		}
		if (!test.empty()) {
			io g(test.c_str());
			vector<sentence> ws;
			tokenize(g, ws);
			nio f(ws);
			parse(f);
		}
	} catch (const char *ex) {
		cerr << ex << endl;
		return 1;
	}
	return 0;
}
