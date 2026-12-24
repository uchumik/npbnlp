#include"usbd_l.h"
#include"util.h"
#include<cstdlib>
#include<cstdio>
#include<fstream>
#include<getopt.h>
#include<iostream>
#include<string>
using namespace std;
using namespace npbnlp;

void dump_letter(io& f, vector<int>& head) {
	for (int i = 0; i < (int)head.size()-1; ++i) {
		int h = head[i], t = head[i+1];
		for (int j = h; j < t; ++j) {
			char buf[5] = {0};
			io::i2c((*f.raw)[j], buf);
			cout << buf;
		}
		cout << endl;
	}
	cout << endl;
}

int main(int argc, char **argv) {
	string test, model("usbd.frozen");
	int n = 5;
	static struct option options[] = {
		{"parse", required_argument, 0, 'p'},
		{"model", required_argument, 0, 'm'},
		{"sequence_type", required_argument, 0, 's'},
		{0, 0, 0, 0}
	};
	try {
		int c, idx = 0;
		while ((c = getopt_long(argc, argv, "n:", options, &idx)) != -1) {
			if (c == 'n') n = atoi(optarg);
			else if (c == 'p') test = optarg;
			else if (c == 'm') model = optarg;
			else if (c == 's') {
				if (string(optarg) != "letter") throw "usbd_infer supports --sequence_type letter only";
			} else throw "invalid argument";
		}
		if (test.empty()) throw "--parse is required";
		cio input(test.c_str());
		ifstream probe(model + ".lm", ios::binary);
		char magic[8] = {0};
		if (probe) probe.read(magic, 8);
		bool is_csr = probe.gcount() == 8 && string(magic, 8) == "NPBCSRA1";
		usbd_l bd(n, is_csr ? smoothing::csr : smoothing::frozen);
		bd.load(model.c_str(), true);
		for (auto i = 0; i < (int)input.chunk->size(); ++i) {
			vector<int> boundaries;
			bd.parse((*input.chunk)[i], boundaries);
			dump_letter((*input.chunk)[i], boundaries);
		}
	} catch (const char *e) {
		cerr << e << endl;
		return 1;
	}
	return 0;
}
