#include<iostream>
#include"chartype.h"
#include"io.h"

using namespace std;
using namespace npbnlp;

int main(int argc, char **argv) {
	chartype type;
	const char *h = *(argv+1);
	int shift = 0;
	while((shift = io::u8size(h)) && *h != '\0') {
		unsigned int c = io::c2i(h, shift);
		cout << c << ":" << h << ":" << shift << endl;
		cout << type.get(c) << endl;
		h += shift;
	}

	return 0;
}
