// A tiny blocking HTTP/1.1 server on 127.0.0.1 for the API client tests (stands in for httpx.MockTransport).
#pragma once

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cctype>
#include <functional>
#include <map>
#include <string>
#include <thread>

struct MockRequest {
    std::string method, path, body;
    std::map<std::string, std::string> headers;  // lower-case names
};

class MockHttp {
public:
    using Handler = std::function<std::pair<int, std::string>(const MockRequest&)>;
    explicit MockHttp(Handler h) : handler_(std::move(h)) {
        fd_ = socket(AF_INET, SOCK_STREAM, 0);
        int one = 1;
        setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        a.sin_port = 0;
        bind(fd_, reinterpret_cast<sockaddr*>(&a), sizeof a);
        socklen_t len = sizeof a;
        getsockname(fd_, reinterpret_cast<sockaddr*>(&a), &len);
        port_ = ntohs(a.sin_port);
        listen(fd_, 16);
        th_ = std::thread([this] { loop(); });
    }
    ~MockHttp() {
        stop_ = true;
        shutdown(fd_, SHUT_RDWR);
        close(fd_);
        th_.join();
    }
    std::string url() const { return "http://127.0.0.1:" + std::to_string(port_); }

private:
    void loop() {
        while (!stop_) {
            int c = accept(fd_, nullptr, nullptr);
            if (c < 0) return;
            serve(c);
            close(c);
        }
    }
    void serve(int c) {
        std::string buf;
        char chunk[4096];
        size_t head_end;
        while ((head_end = buf.find("\r\n\r\n")) == std::string::npos) {
            ssize_t n = read(c, chunk, sizeof chunk);
            if (n <= 0) return;
            buf.append(chunk, static_cast<size_t>(n));
        }
        MockRequest req;
        std::string head = buf.substr(0, head_end);
        size_t eol = head.find("\r\n");
        std::string first = head.substr(0, eol);
        size_t sp1 = first.find(' '), sp2 = first.find(' ', sp1 + 1);
        req.method = first.substr(0, sp1);
        req.path = first.substr(sp1 + 1, sp2 - sp1 - 1);
        size_t pos = eol == std::string::npos ? head.size() : eol + 2;
        while (pos < head.size()) {
            size_t e = head.find("\r\n", pos);
            if (e == std::string::npos) e = head.size();
            std::string line = head.substr(pos, e - pos);
            size_t colon = line.find(':');
            if (colon != std::string::npos) {
                std::string k = line.substr(0, colon), v = line.substr(colon + 1);
                for (char& ch : k) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                while (!v.empty() && v[0] == ' ') v.erase(0, 1);
                req.headers[k] = v;
            }
            pos = e + 2;
        }
        size_t clen = req.headers.count("content-length") ? std::stoul(req.headers["content-length"]) : 0;
        req.body = buf.substr(head_end + 4);
        while (req.body.size() < clen) {
            ssize_t n = read(c, chunk, sizeof chunk);
            if (n <= 0) break;
            req.body.append(chunk, static_cast<size_t>(n));
        }
        auto [status, body] = handler_(req);
        std::string resp = "HTTP/1.1 " + std::to_string(status) + " X\r\nContent-Type: application/json\r\nContent-Length: " +
                           std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        size_t off = 0;
        while (off < resp.size()) {
            ssize_t n = write(c, resp.data() + off, resp.size() - off);
            if (n <= 0) break;
            off += static_cast<size_t>(n);
        }
    }
    Handler handler_;
    int fd_ = -1;
    int port_ = 0;
    std::atomic<bool> stop_{false};
    std::thread th_;
};
