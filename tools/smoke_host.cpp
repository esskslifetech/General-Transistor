#include <cstdio>
#include <cstring>
#include "gt/hyper.hpp"
using namespace gt::hyper;
int main() {
  NetworkDevice nd;
  bool ok = nd.host_connect("127.0.0.1", 18080);
  printf("connect: %d\n", ok);
  printf("connected: %d\n", nd.host_connected());
  nd.host_disconnect();
  printf("disconnected: %d\n", !nd.host_connected());
  return 0;
}