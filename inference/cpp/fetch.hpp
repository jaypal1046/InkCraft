#pragma once

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winhttp.h>
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif
#endif

namespace inkcraft {
namespace fetch_util {

inline std::string get_env_str(const char* name, const std::string& def = "") {
    const char* v = std::getenv(name);
    return (v && *v) ? std::string(v) : def;
}

inline std::string build_release_url(const std::string& name) {
    std::string base = get_env_str("INKCRAFT_BASE_URL");
    if (!base.empty()) {
        if (base.back() == '/') return base + name;
        return base + "/" + name;
    }
    std::string repo = get_env_str("INKCRAFT_REPO", "inkcraft/inkcraft");
    std::string release = get_env_str("INKCRAFT_RELEASE", "v1.0");
    return "https://github.com/" + repo + "/releases/download/" + release + "/" + name;
}

inline void download_file(const std::string& url, const std::string& dest_path) {
    std::filesystem::path dst(dest_path);
    if (dst.has_parent_path()) {
        std::filesystem::create_directories(dst.parent_path());
    }
    std::string part_path = dest_path + ".part";
    std::filesystem::remove(part_path);

#ifdef _WIN32
    auto to_wide = [](const std::string& s) -> std::wstring {
        if (s.empty()) return {};
        int len = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
        if (len <= 0) throw std::runtime_error("UTF-8 conversion failed for URL");
        std::wstring ws(static_cast<size_t>(len), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), ws.data(), len);
        return ws;
    };

    std::wstring wurl = to_wide(url);
    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    uc.dwSchemeLength = static_cast<DWORD>(-1);
    uc.dwHostNameLength = static_cast<DWORD>(-1);
    uc.dwUrlPathLength = static_cast<DWORD>(-1);
    uc.dwExtraInfoLength = static_cast<DWORD>(-1);

    if (!WinHttpCrackUrl(wurl.c_str(), static_cast<DWORD>(wurl.size()), 0, &uc)) {
        throw std::runtime_error("Invalid download URL: " + url);
    }

    std::wstring host(uc.lpszHostName, uc.dwHostNameLength);
    std::wstring path_and_query(uc.lpszUrlPath, uc.dwUrlPathLength);
    if (uc.dwExtraInfoLength > 0) {
        path_and_query.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);
    }
    if (path_and_query.empty()) path_and_query = L"/";

    struct Handle {
        HINTERNET h = nullptr;
        ~Handle() {
            if (h) WinHttpCloseHandle(h);
        }
    };

    DWORD access_type = WINHTTP_ACCESS_TYPE_DEFAULT_PROXY;
#ifdef WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY
    access_type = WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY;
#endif
    Handle session{WinHttpOpen(L"InkCraft/1.0", access_type, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0)};
    if (!session.h) {
        session.h = WinHttpOpen(L"InkCraft/1.0", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    }
    if (!session.h) throw std::runtime_error("WinHttpOpen failed (err=" + std::to_string(GetLastError()) + ")");

    DWORD redirect_policy = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
    WinHttpSetOption(session.h, WINHTTP_OPTION_REDIRECT_POLICY, &redirect_policy, sizeof(redirect_policy));

    Handle conn{WinHttpConnect(session.h, host.c_str(), uc.nPort, 0)};
    if (!conn.h) throw std::runtime_error("WinHttpConnect failed for host (err=" + std::to_string(GetLastError()) + ")");

    DWORD flags = (uc.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
    Handle req{WinHttpOpenRequest(conn.h, L"GET", path_and_query.c_str(), nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags)};
    if (!req.h) throw std::runtime_error("WinHttpOpenRequest failed (err=" + std::to_string(GetLastError()) + ")");

    WinHttpSetOption(req.h, WINHTTP_OPTION_REDIRECT_POLICY, &redirect_policy, sizeof(redirect_policy));

    if (!WinHttpSendRequest(req.h, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0)) {
        throw std::runtime_error("HTTP request failed for " + url + " (err=" + std::to_string(GetLastError()) + ")");
    }
    if (!WinHttpReceiveResponse(req.h, nullptr)) {
        throw std::runtime_error("HTTP response failed for " + url + " (err=" + std::to_string(GetLastError()) + ")");
    }

    DWORD status = 0;
    DWORD status_sz = sizeof(status);
    if (!WinHttpQueryHeaders(req.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                             WINHTTP_HEADER_NAME_BY_INDEX, &status, &status_sz, WINHTTP_NO_HEADER_INDEX)) {
        throw std::runtime_error("Failed to read HTTP status code for " + url);
    }
    if (status < 200 || status >= 300) {
        throw std::runtime_error("HTTP error " + std::to_string(status) + " downloading " + url);
    }

    {
        std::ofstream out(part_path, std::ios::binary);
        if (!out) throw std::runtime_error("Cannot write temporary file: " + part_path);
        std::vector<char> buf(65536);
        while (true) {
            DWORD avail = 0;
            if (!WinHttpQueryDataAvailable(req.h, &avail)) {
                out.close();
                std::filesystem::remove(part_path);
                throw std::runtime_error("WinHttpQueryDataAvailable failed downloading " + url);
            }
            if (avail == 0) break;
            while (avail > 0) {
                DWORD chunk = (avail < static_cast<DWORD>(buf.size())) ? avail : static_cast<DWORD>(buf.size());
                DWORD got = 0;
                if (!WinHttpReadData(req.h, buf.data(), chunk, &got)) {
                    out.close();
                    std::filesystem::remove(part_path);
                    throw std::runtime_error("WinHttpReadData failed downloading " + url);
                }
                if (got == 0) break;
                out.write(buf.data(), static_cast<std::streamsize>(got));
                if (!out) {
                    out.close();
                    std::filesystem::remove(part_path);
                    throw std::runtime_error("Disk write failed for " + part_path);
                }
                avail -= got;
            }
        }
    }
#else
    auto quote_sh = [](const std::string& s) {
        std::string q = "'";
        for (char c : s) {
            if (c == '\'') q += "'\\''";
            else q.push_back(c);
        }
        q.push_back('\'');
        return q;
    };
    std::string cmd = "curl -fsSL -o " + quote_sh(part_path) + " " + quote_sh(url);
    int rc = std::system(cmd.c_str());
    if (rc != 0) {
        std::filesystem::remove(part_path);
        throw std::runtime_error("curl download failed (rc=" + std::to_string(rc) + ") for " + url);
    }
#endif

    std::error_code ec;
    if (!std::filesystem::exists(part_path, ec) || std::filesystem::file_size(part_path, ec) == 0) {
        std::filesystem::remove(part_path, ec);
        throw std::runtime_error("Downloaded empty payload from " + url);
    }
    if (std::filesystem::exists(dst, ec)) {
        std::filesystem::remove(dst, ec);
    }
    std::filesystem::rename(part_path, dst);
}

inline std::string resolve_model_path(const std::string& path, const std::string& override_url_or_name = "") {
    if (std::filesystem::exists(path)) {
        return path;
    }
    if (get_env_str("INKCRAFT_NO_DOWNLOAD") == "1") {
        throw std::runtime_error("Model file not found (INKCRAFT_NO_DOWNLOAD=1): " + path);
    }
    std::string url;
    if (!override_url_or_name.empty() &&
        (override_url_or_name.rfind("http://", 0) == 0 || override_url_or_name.rfind("https://", 0) == 0)) {
        url = override_url_or_name;
    } else {
        std::string name = override_url_or_name.empty()
                               ? std::filesystem::path(path).filename().string()
                               : override_url_or_name;
        url = build_release_url(name);
    }
    std::cerr << path << " not found: downloading from " << url << "\n";
    download_file(url, path);
    return path;
}

}  // namespace fetch_util
}  // namespace inkcraft
