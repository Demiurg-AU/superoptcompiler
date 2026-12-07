package main
/*
#cgo CFLAGS: -I../../runtime
#cgo LDFLAGS: -lsuperopt_adapter
#include <stdlib.h>
#include "interop.h"
*/
import "C"
import("bufio";"fmt";"os";"strconv";"strings";"unsafe")
func work() int {
    if len(os.Args)!=4{return 2}
    path:=C.CString(os.Args[1]); hash:=C.CString(os.Args[2]); defer C.free(unsafe.Pointer(path)); defer C.free(unsafe.Pointer(hash))
    abi,err:=strconv.ParseUint(os.Args[3],10,32); if err!=nil{return 2}
    var h *C.so_handle
    if rc:=C.so_open(path,hash,C.uint(abi),&h);rc!=0{return int(rc)}
    defer C.so_close(h)
    scanner:=bufio.NewScanner(os.Stdin)
    for scanner.Scan(){
        words:=strings.Fields(scanner.Text());if len(words)!=3{return 2}
        var values [3]C.uint64_t
        for i,s:=range words {v,e:=strconv.ParseUint(s,10,64);if e!=nil{return 2};values[i]=C.uint64_t(v)}
        var out C.uint64_t
        if rc:=C.so_call(h,&values[0],3,&out);rc!=0{return int(rc)}
        fmt.Println(uint64(out))
    }
    if scanner.Err()!=nil{return 2};return 0
}
func main(){os.Exit(work())}
