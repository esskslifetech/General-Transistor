#include <cstdio>
#include <cstring>
#include "gt/hyper.hpp"
using namespace gt::hyper;
int main() {
  NetworkDevice nd;
  u8 mac[6] = {0x52,0x54,0x00,0x12,0x34,0x56};
  nd.set_mac(mac);
  nd.set_ip(0xC0A80002);
  // Build ICMP echo request frame: dst mac (broadcast), src mac, ethertype 0800
  // Ethernet 14 + IP 20 + ICMP 8 = 42 bytes
  u8 frame[60] = {};
  // dst mac broadcast
  for (int i=0;i<6;i++) frame[i]=0xFF;
  // src mac
  for (int i=0;i<6;i++) frame[6+i]=0xAA;
  frame[12]=0x08; frame[13]=0x00;
  // IP header
  u8* ip = frame+14;
  ip[0]=0x45; ip[1]=0; 
  // total len 28
  ip[2]=0; ip[3]=28;
  ip[4]=0; ip[5]=1; ip[6]=0; ip[7]=0;
  ip[8]=64; ip[9]=1;
  // checksum placeholder
  ip[10]=0; ip[11]=0;
  // src 192.168.0.1
  ip[12]=192;ip[13]=168;ip[14]=0;ip[15]=1;
  // dst 192.168.0.2
  ip[16]=192;ip[17]=168;ip[18]=0;ip[19]=2;
  // ICMP
  u8* ic = ip+20;
  ic[0]=8; ic[1]=0; // echo request
  ic[2]=0; ic[3]=0; // checksum placeholder
  ic[4]=0; ic[5]=1; // id
  ic[6]=0; ic[7]=1; // seq
  nd.send(frame, 42);
  // recv reply
  u8 buf[200]; memset(buf,0,sizeof(buf));
  size_t n = nd.recv(buf, sizeof(buf));
  printf("reply bytes: %zu\n", n);
  if (n >= 14) {
    printf("ethertype: %02x%02x\n", buf[12], buf[13]);
    if (n >= 34) printf("icmp type: %d\n", buf[14+20]);
  }
  return 0;
}