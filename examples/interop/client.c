/* stdin: triples of uint64 decimal values. argv: artifact, trusted digest, ABI. */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <string.h>
#include "interop.h"
int main(int argc,char **argv) {
    if (argc!=4) return SO_INPUT;
    so_handle *h=NULL;
    int code=so_open(argv[1],argv[2],(unsigned)strtoul(argv[3],NULL,10),&h);
    if(code) return code;
    uint64_t values[3],result;
    while (1) {
        char words[3][128];
        int n=scanf("%127s %127s %127s",words[0],words[1],words[2]);
        if(n==EOF) break;
        if(n!=3) { so_close(h); return SO_INPUT; }
        for (int i=0;i<3;i++) {
            char *end=NULL; errno=0;
            if (!words[i][0] || strspn(words[i],"0123456789")!=strlen(words[i])) { so_close(h); return SO_INPUT; }
            values[i]=strtoull(words[i],&end,10);
            if(errno || *end) { so_close(h); return SO_INPUT; }
        }
        code=so_call(h,values,3,&result);
        if(code) { so_close(h); return code; }
        printf("%" PRIu64 "\n",result);
    }
    so_close(h); return 0;
}
