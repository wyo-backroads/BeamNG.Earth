#define WIN32_LEAN_AND_MEAN
#define UNICODE
#include <windows.h>
#include <shellapi.h>
#include <bcrypt.h>
#include <stdio.h>
#include <wchar.h>
#include "payload.h"

static unsigned char block[262144];
static BCRYPT_ALG_HANDLE alg;
static int copyBytes(HANDLE in,HANDLE out,DWORD len,BYTE *digest){
    DWORD n,got,written;
    BCRYPT_HASH_HANDLE hash=NULL;
    if (digest && BCryptCreateHash(alg,&hash,NULL,0,NULL,0,0)) return 0;
    while(len){
        n=len<sizeof block?len:sizeof block;
        if (!ReadFile(in,block,n,&got,NULL) || got!=n) return 0;
        if (digest && BCryptHashData(hash,block,n,0)) return 0;
        if (out && (!WriteFile(out,block,n,&written,NULL) || written!=n)) return 0;
        len-=n;
    }
    if (digest){
        if (BCryptFinishHash(hash,digest,32,0)) return 0;
        BCryptDestroyHash(hash);
    }
    return 1;
}
static int folder(const wchar_t *path){
    if(!CreateDirectoryW(path,NULL) && GetLastError()!=ERROR_ALREADY_EXISTS) return 0;
    DWORD attrs=GetFileAttributesW(path);
    return (attrs&FILE_ATTRIBUTE_DIRECTORY) && !(attrs&FILE_ATTRIBUTE_REPARSE_POINT);
}
static int launch(int test){
    wchar_t self[32768], root[512], temp[512], cmd[36000], exe[512];
    DWORD n=GetModuleFileNameW(NULL,self,32768);
    if(!n || n>=32768) return 10;
    DWORD len=GetEnvironmentVariableW(L"LOCALAPPDATA",root,512);
    if(!len || len>135) return 11;
    if(!SetCurrentDirectoryW(root)) return 12;
    if(!folder(L"Atlas") || !folder(L"Atlas\\Builds") || !folder(L"Atlas\\Builds\\" BUILD_ID)) return 13;
    wcscat(root,L"\\Atlas\\Builds\\" BUILD_ID);
    if(!SetCurrentDirectoryW(root) || !folder(L".venv") || !folder(L".venv\\Scripts")) return 14;
    HANDLE mutex=CreateMutexW(NULL,FALSE,L"Local\\AtlasExtract" BUILD_ID);
    if(!mutex || WaitForSingleObject(mutex,120000)==WAIT_TIMEOUT) return 15;
    HANDLE in=CreateFileW(self,GENERIC_READ,FILE_SHARE_READ,NULL,OPEN_EXISTING,0,NULL);
    if(in==INVALID_HANDLE_VALUE) return 16;
    DWORD size=GetFileSize(in,NULL);
    if(size<PAYLOAD_LEN || size==INVALID_FILE_SIZE) return 17;
    if (BCryptOpenAlgorithmProvider(&alg,BCRYPT_SHA256_ALGORITHM,NULL,0)) return 18;
    BYTE digest[32];
    DWORD base=size-PAYLOAD_LEN;
    SetFilePointer(in,base,NULL,FILE_BEGIN);
    if(!copyBytes(in,NULL,PAYLOAD_LEN,digest) || memcmp(digest,expected,32)) return 19;
    for(int i=0; entries[i].name; ++i){
        const wchar_t *name=entries[i].name;
        HANDLE old=CreateFileW(name,GENERIC_READ,FILE_SHARE_READ,NULL,OPEN_EXISTING,0,NULL);
        if(old!=INVALID_HANDLE_VALUE){
            int ok=GetFileSize(old,NULL)==entries[i].len && copyBytes(old,NULL,entries[i].len,digest) && !memcmp(digest,entries[i].sha,32);
            CloseHandle(old);
            if(ok) continue;
        }
        swprintf(temp,512,L"%ls.%lu.part",name,GetCurrentProcessId());
        HANDLE out=CreateFileW(temp,GENERIC_WRITE,0,NULL,CREATE_ALWAYS,0,NULL);
        if(out==INVALID_HANDLE_VALUE) return 20;
        SetFilePointer(in,base+entries[i].offset,NULL,FILE_BEGIN);
        int ok=copyBytes(in,out,entries[i].len,digest);
        CloseHandle(out);
        if(!ok || memcmp(digest,entries[i].sha,32) || !MoveFileExW(temp,name,MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)) return 21;
    }
    CloseHandle(in);
    BCryptCloseAlgorithmProvider(alg,0);
    swprintf(exe,512,L"%ls\\.venv\\Scripts\\python.exe",root);
    swprintf(cmd,36000,L"\"%ls\" -B -X utf8 atlas_boot.py \"%ls\"%ls",exe,self,test?L" --self-test":L"");
    STARTUPINFOW si={0};
    PROCESS_INFORMATION pi={0};
    si.cb=sizeof(si);
    SECURITY_ATTRIBUTES attr={sizeof(attr),NULL,TRUE};
    HANDLE nullfile=CreateFileW(L"NUL",GENERIC_READ|GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,&attr,OPEN_EXISTING,0,NULL);
    si.dwFlags=STARTF_USESTDHANDLES;
    si.hStdInput=si.hStdOutput=si.hStdError=nullfile;
    if(!CreateProcessW(exe,cmd,NULL,NULL,TRUE,CREATE_NO_WINDOW,NULL,root,&si,&pi)) return 22;
    CloseHandle(nullfile);
    CloseHandle(pi.hThread);
    ReleaseMutex(mutex);
    CloseHandle(mutex);
    WaitForSingleObject(pi.hProcess,INFINITE);
    DWORD status=0;
    GetExitCodeProcess(pi.hProcess,&status);
    CloseHandle(pi.hProcess);
    return status;
}
int WINAPI WinMain(HINSTANCE a,HINSTANCE b,LPSTR line,int show){
    int test=!strcmp(line,"--self-test");
    int code=launch(test);
    if(code && !test){
        wchar_t msg[330];
        swprintf(msg,330,L"Atlas could not start (code %d). Check free space, Windows security and the download checksum. See %%LOCALAPPDATA%%\\Atlas\\startup.txt if available.",code);
        MessageBoxW(NULL,msg,L"Atlas",MB_ICONERROR);
    }
    return code;
}
