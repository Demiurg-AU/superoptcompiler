#include <array>
#include <charconv>
#include <cstdint>
#include <iostream>
#include <memory>
#include "interop.h"
int main(int argc,char **argv) {
    if(argc!=4) return SO_INPUT;
    so_handle *raw=nullptr;
    int code=so_open(argv[1],argv[2],static_cast<unsigned>(std::stoul(argv[3])),&raw);
    if(code) return code;
    std::unique_ptr<so_handle,decltype(&so_close)> h(raw,so_close);
    std::array<uint64_t,3> values; uint64_t result;
    std::array<std::string,3> words;
    while(std::cin>>words[0]) {
        if(!(std::cin>>words[1]>>words[2])) return SO_INPUT;
        for(size_t i=0;i<3;i++) {
            auto r=std::from_chars(words[i].data(),words[i].data()+words[i].size(),values[i]);
            if(r.ec!=std::errc{} || r.ptr!=words[i].data()+words[i].size()) return SO_INPUT;
        }
        code=so_call(h.get(),values.data(),values.size(),&result);
        if(code) return code;
        std::cout<<result<<'\n';
    }
    return std::cin.eof() ? 0 : SO_INPUT;
}
