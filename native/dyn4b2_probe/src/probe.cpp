#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
struct Api {
    decltype(&llama_version) version=nullptr;
    decltype(&llama_backend_init) backend_init=nullptr;
    decltype(&llama_backend_free) backend_free=nullptr;
    decltype(&llama_supports_gpu_offload) gpu_support=nullptr;
    decltype(&llama_model_default_params) model_defaults=nullptr;
    decltype(&llama_context_default_params) context_defaults=nullptr;
    decltype(&llama_model_load_from_file) model_load=nullptr;
    decltype(&llama_model_free) model_free=nullptr;
    decltype(&llama_init_from_model) context_init=nullptr;
    decltype(&llama_free) context_free=nullptr;
    decltype(&llama_model_get_vocab) model_vocab=nullptr;
    decltype(&llama_model_n_embd) model_width=nullptr;
    decltype(&llama_model_n_embd_inp) input_width=nullptr;
    decltype(&llama_model_n_layer) layers=nullptr;
    decltype(&llama_model_desc) describe=nullptr;
    decltype(&llama_model_meta_val_str) meta_string=nullptr;
    decltype(&llama_vocab_n_tokens) vocab_size=nullptr;
    decltype(&llama_vocab_bos) vocab_bos=nullptr;
    decltype(&llama_set_embeddings_layer_inp) capture_layer=nullptr;
    decltype(&llama_get_embeddings_layer_inp) get_layer=nullptr;
    decltype(&llama_batch_ext_init) batch_init=nullptr;
    decltype(&llama_batch_ext_free) batch_free=nullptr;
    decltype(&llama_batch_ext_clear) batch_clear=nullptr;
    decltype(&llama_batch_ext_add_token) add_token=nullptr;
    decltype(&llama_batch_ext_add_embd) add_embd=nullptr;
    decltype(&llama_batch_ext_set_pos) set_pos=nullptr;
    decltype(&llama_batch_ext_set_output_logits) set_logits=nullptr;
    decltype(&llama_process) process=nullptr;
    decltype(&llama_get_logits_ith) get_logits=nullptr;
    decltype(&llama_get_memory) get_memory=nullptr;
    decltype(&llama_memory_clear) memory_clear=nullptr;
    decltype(&llama_n_ctx) n_ctx=nullptr;
};

template<class T> T symbol(HMODULE m,const char* n) {
    FARPROC p=GetProcAddress(m,n);
    if(!p){std::ostringstream s;s<<"Missing export "<<n<<"; Win32 error="<<GetLastError();throw std::runtime_error(s.str());}
    return reinterpret_cast<T>(p);
}
Api load_api(HMODULE m) {
    Api a;
#define LOAD(member,name) a.member=symbol<decltype(a.member)>(m,#name)
    LOAD(version,llama_version); LOAD(backend_init,llama_backend_init); LOAD(backend_free,llama_backend_free);
    LOAD(gpu_support,llama_supports_gpu_offload); LOAD(model_defaults,llama_model_default_params);
    LOAD(context_defaults,llama_context_default_params); LOAD(model_load,llama_model_load_from_file);
    LOAD(model_free,llama_model_free); LOAD(context_init,llama_init_from_model); LOAD(context_free,llama_free);
    LOAD(model_vocab,llama_model_get_vocab); LOAD(model_width,llama_model_n_embd); LOAD(input_width,llama_model_n_embd_inp);
    LOAD(layers,llama_model_n_layer); LOAD(describe,llama_model_desc); LOAD(meta_string,llama_model_meta_val_str);
    LOAD(vocab_size,llama_vocab_n_tokens); LOAD(vocab_bos,llama_vocab_bos);
    LOAD(capture_layer,llama_set_embeddings_layer_inp); LOAD(get_layer,llama_get_embeddings_layer_inp);
    LOAD(batch_init,llama_batch_ext_init); LOAD(batch_free,llama_batch_ext_free); LOAD(batch_clear,llama_batch_ext_clear);
    LOAD(add_token,llama_batch_ext_add_token); LOAD(add_embd,llama_batch_ext_add_embd);
    LOAD(set_pos,llama_batch_ext_set_pos); LOAD(set_logits,llama_batch_ext_set_output_logits);
    LOAD(process,llama_process); LOAD(get_logits,llama_get_logits_ith); LOAD(get_memory,llama_get_memory);
    LOAD(memory_clear,llama_memory_clear); LOAD(n_ctx,llama_n_ctx);
#undef LOAD
    return a;
}
struct Diff { bool finite=false; double max_abs=0,mean_abs=0,rmse=0,cosine=0; };
Diff compare(const std::vector<float>& a,const std::vector<float>& b) {
    if(a.empty()||a.size()!=b.size())throw std::runtime_error("Logit vectors have incompatible sizes.");
    double s=0,s2=0,dot=0,na=0,nb=0,mx=0;bool ok=true;
    for(size_t i=0;i<a.size();++i){double x=a[i],y=b[i],d=std::abs(x-y);ok=ok&&std::isfinite(x)&&std::isfinite(y);s+=d;s2+=d*d;dot+=x*y;na+=x*x;nb+=y*y;mx=std::max(mx,d);}
    double den=std::sqrt(na*nb);return {ok,mx,s/a.size(),std::sqrt(s2/a.size()),den>0?dot/den:0};
}
bool finite_values(const std::vector<float>& v){return std::all_of(v.begin(),v.end(),[](float x){return std::isfinite(x);});}
std::vector<float> logits(Api& a,llama_context* c,int32_t n){float* p=a.get_logits(c,-1);if(!p)throw std::runtime_error("llama_get_logits_ith returned null.");return {p,p+n};}
void reset(Api& a,llama_context* c,llama_batch_ext* b){a.memory_clear(a.get_memory(c),true);a.batch_clear(b);}
std::vector<float> eval_token(Api& a,llama_context* c,llama_batch_ext* b,llama_token id,int32_t n){
    reset(a,c,b);int32_t i=a.add_token(b,0,id);if(i<0)throw std::runtime_error("add_token failed: "+std::to_string(i));
    llama_pos pos=0;if(!a.set_pos(b,i,&pos)||!a.set_logits(b,i,true))throw std::runtime_error("Could not configure token batch.");
    int32_t rc=a.process(c,LLAMA_PROCESS_TYPE_DECODE,b);if(rc)throw std::runtime_error("process(token) failed: "+std::to_string(rc));return logits(a,c,n);
}
std::vector<float> eval_embd(Api& a,llama_context* c,llama_batch_ext* b,const std::vector<float>& v,int32_t width,int32_t n){
    if(v.size()!=static_cast<size_t>(width))throw std::runtime_error("External vector width mismatch.");
    reset(a,c,b);llama_embd e{v.data(),1,static_cast<size_t>(width)};int32_t i=a.add_embd(b,0,e);
    if(i<0)throw std::runtime_error("add_embd failed: "+std::to_string(i));
    llama_pos pos=0;if(!a.set_pos(b,i,&pos)||!a.set_logits(b,i,true))throw std::runtime_error("Could not configure embedding batch.");
    int32_t rc=a.process(c,LLAMA_PROCESS_TYPE_DECODE,b);if(rc)throw std::runtime_error("process(embedding) failed: "+std::to_string(rc));return logits(a,c,n);
}
std::vector<float> seeded_like(const std::vector<float>& ref){
    std::mt19937 rng(1701);std::normal_distribution<float> d(0,1);std::vector<float> v(ref.size());double a=0,b=0;
    for(float x:ref)a+=double(x)*x;for(float& x:v){x=d(rng);b+=double(x)*x;}
    double ra=std::sqrt(a/ref.size()),rb=std::sqrt(b/v.size());if(!(ra>0)||!(rb>0))throw std::runtime_error("Cannot normalize perturbation control.");
    float scale=static_cast<float>(ra/rb);for(float& x:v)x*=scale;return v;
}
void emit(std::ofstream& o,const char* k,const Diff& d){o<<k<<".finite="<<(d.finite?"true":"false")<<'\n'<<k<<".max_abs="<<d.max_abs<<'\n'<<k<<".mean_abs="<<d.mean_abs<<'\n'<<k<<".rmse="<<d.rmse<<'\n'<<k<<".cosine="<<d.cosine<<'\n';}

int wmain(int argc,wchar_t** argv){
    fs::path runtime,model_path,report;
    for(int i=1;i<argc;++i){std::wstring k=argv[i];if(k==L"--runtime-dir"&&i+1<argc)runtime=argv[++i];else if(k==L"--model"&&i+1<argc)model_path=argv[++i];else if(k==L"--report"&&i+1<argc)report=argv[++i];else{std::wcerr<<L"Unknown/incomplete argument: "<<k<<L'\n';return 2;}}
    if(runtime.empty()||model_path.empty()||report.empty()||!fs::is_directory(runtime)||!fs::is_regular_file(model_path)){std::wcerr<<L"Invalid runtime/model/report path.\n";return 2;}
    std::ofstream out(report,std::ios::trunc);if(!out){std::wcerr<<L"Cannot create report.\n";return 2;}
    out<<std::fixed<<std::setprecision(9)<<"DYN4B2_NATIVE_PROBE\nprobe_schema=1\n";
    HMODULE dll=nullptr;Api a;llama_model* m=nullptr;llama_context* c=nullptr;llama_batch_ext* b=nullptr;bool backend=false;int result=1;
    try{
        fs::path dp=runtime/L"llama.dll";if(!fs::is_regular_file(dp))throw std::runtime_error("llama.dll not found.");
        SetDllDirectoryW(runtime.c_str());dll=LoadLibraryExW(dp.c_str(),nullptr,LOAD_WITH_ALTERED_SEARCH_PATH);
        if(!dll)throw std::runtime_error("LoadLibraryExW failed; Win32 error="+std::to_string(GetLastError()));
        a=load_api(dll);a.backend_init();backend=true;
        out<<"llama_cpp_version="<<(a.version()?a.version():"unknown")<<'\n'<<"runtime_dll_size_bytes="<<fs::file_size(dp)<<'\n'<<"model_size_bytes="<<fs::file_size(model_path)<<'\n'<<"gpu_offload_supported="<<(a.gpu_support()?"true":"false")<<'\n';
        if(!a.gpu_support())throw std::runtime_error("Runtime DLL has no GPU-offload support.");
        auto mp=a.model_defaults();mp.n_gpu_layers=99;ULONGLONG t0=GetTickCount64();m=a.model_load(model_path.string().c_str(),mp);ULONGLONG t1=GetTickCount64();
        if(!m)throw std::runtime_error("llama_model_load_from_file returned null.");
        char archbuf[256]={},desc[512]={};if(a.meta_string(m,"general.architecture",archbuf,sizeof(archbuf))<0)std::strcpy(archbuf,"unknown");
        a.describe(m,desc,sizeof(desc));std::string arch=archbuf;int32_t width=a.model_width(m),iw=a.input_width(m),nl=a.layers(m);
        const llama_vocab* vocab=a.model_vocab(m);if(!vocab)throw std::runtime_error("model vocab is null.");
        int32_t nv=a.vocab_size(vocab);llama_token bos=a.vocab_bos(vocab);
        out<<"model_architecture="<<arch<<'\n'<<"model_description="<<desc<<'\n'<<"model_hidden_width="<<width<<'\n'<<"model_input_width="<<iw<<'\n'<<"model_layer_count="<<nl<<'\n'<<"vocab_size="<<nv<<'\n'<<"bos_token_id="<<bos<<'\n'<<"requested_gpu_layers=99\n"<<"model_load_ms="<<(t1-t0)<<'\n';
        if(arch!="qwen3")throw std::runtime_error("This first fixture probe supports qwen3 only; detected "+arch);
        if(width<=0||iw!=width||nv<=0||bos<0||bos>=nv)throw std::runtime_error("Unexpected dimensions or vocabulary.");
        auto cp=a.context_defaults();cp.n_ctx=64;cp.n_batch=1;cp.n_ubatch=1;cp.n_seq_max=1;cp.n_threads=4;cp.n_threads_batch=4;cp.no_perf=false;
        t0=GetTickCount64();c=a.context_init(m,cp);t1=GetTickCount64();if(!c)throw std::runtime_error("llama_init_from_model returned null.");
        out<<"context_size_actual="<<a.n_ctx(c)<<'\n'<<"context_create_ms="<<(t1-t0)<<'\n';
        // Qwen3's b12811 graph stores the input to transformer block 0 in t_layer_inp[0].
        // This fixture has no LoRA and Qwen3 does not apply an embedding scale here.
        a.capture_layer(c,0,true);b=a.batch_init(c);if(!b)throw std::runtime_error("llama_batch_ext_init returned null.");
        t0=GetTickCount64();auto base=eval_token(a,c,b,bos,nv);t1=GetTickCount64();if(!finite_values(base))throw std::runtime_error("Baseline logits contain NaN/Inf.");
        float* tap=a.get_layer(c,0);if(!tap)throw std::runtime_error("Layer-0 read-only capture returned null.");
        std::vector<float> captured(tap,tap+iw);if(!finite_values(captured))throw std::runtime_error("Captured embedding contains NaN/Inf.");
        auto replay=eval_embd(a,c,b,captured,iw,nv);auto replay2=eval_embd(a,c,b,captured,iw,nv);
        std::vector<float> zero(static_cast<size_t>(iw),0.0f);auto zero_logits=eval_embd(a,c,b,zero,iw,nv);
        auto perturb=seeded_like(captured);auto perturb_logits=eval_embd(a,c,b,perturb,iw,nv);
        auto base_again=eval_token(a,c,b,bos,nv);
        Diff noop=compare(base,replay),repeat=compare(replay,replay2),zero_diff=compare(base,zero_logits),perturb_diff=compare(base,perturb_logits),reset_diff=compare(base,base_again);
        bool p_noop=noop.finite&&noop.max_abs<=1e-4&&noop.rmse<=1e-5;
        bool p_repeat=repeat.finite&&repeat.max_abs<=1e-4,p_reset=reset_diff.finite&&reset_diff.max_abs<=1e-4;
        bool p_finite=zero_diff.finite&&perturb_diff.finite,p_effect=perturb_diff.max_abs>1e-4;
        double sq=0;for(float x:captured)sq+=double(x)*x;
        out<<"baseline_token=bos\n"<<"baseline_forward_ms="<<(t1-t0)<<'\n'<<"capture_layer=0\n"<<"capture_width="<<captured.size()<<'\n'<<"capture_rms="<<std::sqrt(sq/captured.size())<<'\n';
        emit(out,"captured_embedding_replay_vs_token",noop);emit(out,"embedding_replay_repeatability",repeat);emit(out,"zero_vector_perturbation_control",zero_diff);emit(out,"seeded_nonzero_perturbation_control",perturb_diff);emit(out,"baseline_after_memory_reset",reset_diff);
        out<<"gate_noop_parity="<<(p_noop?"PASS":"FAIL")<<'\n'<<"gate_embedding_repeatability="<<(p_repeat?"PASS":"FAIL")<<'\n'<<"gate_memory_reset="<<(p_reset?"PASS":"FAIL")<<'\n'<<"gate_control_outputs_finite="<<(p_finite?"PASS":"FAIL")<<'\n'<<"gate_nonzero_perturbation_changes_logits="<<(p_effect?"PASS":"FAIL")<<'\n'<<"training_performed=false\n"<<"model_file_write_attempted=false\n"<<"interpretation=Input embedding path only; not arbitrary hidden-layer injection.\n";
        bool pass=p_noop&&p_repeat&&p_reset&&p_finite&&p_effect;out<<"overall_gate="<<(pass?"PASS":"FAIL")<<'\n';result=pass?0:10;
    }catch(const std::exception& e){out<<"error="<<e.what()<<'\n'<<"overall_gate=ERROR\n";std::cerr<<"PROBE ERROR: "<<e.what()<<'\n';result=1;}
    out.flush();if(b&&a.batch_free)a.batch_free(b);if(c&&a.context_free)a.context_free(c);if(m&&a.model_free)a.model_free(m);if(backend&&a.backend_free)a.backend_free();if(dll)FreeLibrary(dll);SetDllDirectoryW(nullptr);return result;
}
