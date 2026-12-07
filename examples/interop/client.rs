use std::{env,ffi::{CString,c_char,c_void},io::{self,BufRead}};
#[link(name="superopt_adapter")]
unsafe extern "C" {
    fn so_open(path:*const c_char,sha:*const c_char,abi:u32,out:*mut *mut c_void)->i32;
    fn so_call(h:*mut c_void,values:*const u64,count:usize,out:*mut u64)->i32;
    fn so_close(h:*mut c_void);
}
struct Handle(*mut c_void);
impl Drop for Handle { fn drop(&mut self) { unsafe { so_close(self.0) } } }
fn work()->Result<(),i32> {
    let a:Vec<String>=env::args().collect(); if a.len()!=4 { return Err(2) }
    let path=CString::new(a[1].as_str()).map_err(|_|2)?;
    let sha=CString::new(a[2].as_str()).map_err(|_|2)?;
    let abi=a[3].parse::<u32>().map_err(|_|2)?;
    let mut raw=std::ptr::null_mut();
    let rc=unsafe {so_open(path.as_ptr(),sha.as_ptr(),abi,&mut raw)};
    if rc!=0 { return Err(rc) } let h=Handle(raw);
    for line in io::stdin().lock().lines() {
        let line=line.map_err(|_|2)?;
        let values:Vec<u64>=line.split_whitespace().map(str::parse).collect::<Result<_,_>>().map_err(|_|2)?;
        if values.len()!=3 {return Err(2)}
        let mut out=0; let rc=unsafe {so_call(h.0,values.as_ptr(),values.len(),&mut out)};
        if rc!=0 {return Err(rc)} println!("{}",out);
    }
    Ok(())
}
fn main(){ if let Err(code)=work(){std::process::exit(code)} }
