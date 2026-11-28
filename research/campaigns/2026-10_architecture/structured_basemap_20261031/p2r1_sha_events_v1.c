/* Exact P2 SHA256 counter words. Integer encoding is explicitly little endian.
 * OpenSSL contexts reuse only a role/seed/update prefix; the hash message and
 * rejection law are identical to p2r1_events_v1.py. No floating fast math.
 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <openssl/sha.h>

static void le64(unsigned char *p, uint64_t x) {
    for (int i=0; i<8; ++i) p[i]=(unsigned char)(x>>(8*i));
}
static void prefix(SHA256_CTX *ctx, const char *role, uint64_t seed, uint64_t update) {
    static const unsigned char protocol[]="P2-R1-counter-sha256-v1";
    unsigned char size[2], tail[16];
    size_t n=strlen(role); size[0]=n&255; size[1]=(n>>8)&255;
    le64(tail,seed); le64(tail+8,update);
    SHA256_Init(ctx); SHA256_Update(ctx,protocol,sizeof(protocol));
    SHA256_Update(ctx,size,2); SHA256_Update(ctx,role,n); SHA256_Update(ctx,tail,16);
}
static uint64_t word(const SHA256_CTX *base, uint64_t event, uint64_t endpoint, uint64_t attempt) {
    SHA256_CTX ctx=*base; unsigned char tail[24], digest[32];
    le64(tail,event); le64(tail+8,endpoint); le64(tail+16,attempt);
    SHA256_Update(&ctx,tail,24); SHA256_Final(digest,&ctx);
    uint64_t result=0; for (int i=0; i<8; ++i) result|=((uint64_t)digest[i])<<(8*i);
    return result;
}
static uint64_t uniform(const SHA256_CTX *base, uint64_t n, uint64_t event,
                        uint64_t endpoint, uint64_t *attempt) {
    /* remainder=2^64 mod n; zero remainder accepts every uint64 word. */
    uint64_t remainder=((UINT64_MAX%n)+1)%n;
    uint64_t limit=(uint64_t)0-remainder;
    for (;;) {
        uint64_t value=word(base,event,endpoint,*attempt); ++*attempt;
        if (!remainder || value<limit) return value%n;
    }
}
int p2_events(uint64_t n, uint64_t m, const double *cdf, const uint32_t *ga,
              const uint32_t *gb, uint64_t update, uint32_t *a, uint32_t *b,
              int64_t *edges, uint64_t *attempts) {
    if (n<2 || n>((uint64_t)1<<32) || !m) return 1;
    SHA256_CTX pos,first,second;
    prefix(&pos,"root/positive-edge",2026103002ULL,update);
    prefix(&first,"root/negative-first",2026103002ULL,update);
    prefix(&second,"root/negative-second",2026103002ULL,update);
    *attempts=0;
    for (uint64_t event=0; event<1638; ++event) {
        double u=(double)(word(&pos,event,0,0)>>11)/9007199254740992.0;
        uint64_t lo=0,hi=m;
        while (lo<hi) { uint64_t mid=lo+(hi-lo)/2; if (cdf[mid]<=u) lo=mid+1; else hi=mid; }
        if (lo==m) return 2;
        a[event]=ga[lo]; b[event]=gb[lo]; edges[event]=(int64_t)lo;
    }
    for (uint64_t event=1638; event<16384; ++event) {
        uint64_t used=0; a[event]=(uint32_t)uniform(&first,n,event,0,&used); *attempts+=used;
        used=0;
        do { b[event]=(uint32_t)uniform(&second,n,event,1,&used); } while (a[event]==b[event]);
        *attempts+=used; edges[event]=-1;
    }
    return 0;
}
