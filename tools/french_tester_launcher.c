/* Windows x64 bootstrap for the extracted French tester. The BAT and Python
 * launchers own dependency setup, world readiness and BeamNG.drive discovery. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>

#define COUNT_OF(array) (sizeof(array) / sizeof((array)[0]))

static int show_error(const wchar_t *message)
{
    MessageBoxW(NULL, message, L"BeamNG.Earth French Tester", MB_OK | MB_ICONERROR);
    return 1;
}

int main(void)
{
    static wchar_t directory[32768];
    const wchar_t batch[] = L"tester_france.bat";
    const wchar_t cmd_suffix[] = L"\\cmd.exe";
    wchar_t shell[MAX_PATH];
    wchar_t command[] = L"cmd.exe /d /v:off /c tester_france.bat --launch-game";
    DWORD length = GetModuleFileNameW(NULL, directory, COUNT_OF(directory));
    if (!length || length >= COUNT_OF(directory))
        return show_error(L"The launcher could not find its own folder.");

    wchar_t *basename = wcsrchr(directory, L'\\');
    if (basename == NULL || (size_t)(basename - directory) + 1 + COUNT_OF(batch) > COUNT_OF(directory))
        return show_error(L"The launcher could not read its own folder.");
    ++basename;
    wmemcpy(basename, batch, COUNT_OF(batch));
    DWORD attributes = GetFileAttributesW(directory);
    if (attributes == INVALID_FILE_ATTRIBUTES || (attributes & FILE_ATTRIBUTE_DIRECTORY))
        return show_error(L"Extract the full French tester ZIP and keep this launcher beside tester_france.bat.");
    *basename = L'\0';

    UINT shell_length = GetSystemDirectoryW(shell, COUNT_OF(shell));
    if (!shell_length || shell_length + COUNT_OF(cmd_suffix) > COUNT_OF(shell))
        return show_error(L"The launcher could not locate the Windows command processor.");
    wmemcpy(shell + shell_length, cmd_suffix, COUNT_OF(cmd_suffix));

    STARTUPINFOW startup = {0};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION child;
    if (!CreateProcessW(shell, command, NULL, NULL, FALSE, 0, NULL, directory, &startup, &child))
        return show_error(L"The tester could not start. Try opening tester_france.bat in the extracted folder.");

    CloseHandle(child.hThread);
    DWORD status = 1;
    if (WaitForSingleObject(child.hProcess, INFINITE) == WAIT_OBJECT_0)
        GetExitCodeProcess(child.hProcess, &status);
    CloseHandle(child.hProcess);
    return (int)status;
}
