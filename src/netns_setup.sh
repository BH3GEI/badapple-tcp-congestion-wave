#!/bin/bash
# Four-network-namespace isolated shared-bottleneck topology (Linux, requires root).
#   ns_sender   (10.77.1.2/24) -> ns_router -> ns_sink (10.77.3.2/24)   UDP pulses (Flow S)
#   ns_receiver (10.77.2.2/24) -> ns_router -> ns_sink (10.77.3.2/24)   TCP Flow R
# Both flows share the router egress device veth_bn, configured as
#   root netem delay <delay_ms> + child tbf rate <rate_mbit> burst <burst_kbit> limit <limit_kb>.
# Direct sender<->receiver forwarding is dropped in ns_router (iptables FORWARD DROP).
# The real flows are forwarded through the router only and traverse veth_bn.
#
# usage: netns_setup.sh up [limit_kb delay_ms rate_mbit burst_kbit] | down | status
# defaults: limit_kb=48 delay_ms=3 rate_mbit=25 burst_kbit=16
LIMIT_KB=${2:-48}; DELAY_MS=${3:-3}; RATE=${4:-25}; BURST=${5:-16}
NS_LIST="ns_sender ns_receiver ns_router ns_sink"

UP() {
  for n in $NS_LIST; do ip netns del "$n" 2>/dev/null || true; done
  for n in $NS_LIST; do ip netns add "$n"; done

  # sender <-> router
  ip link add veth_s type veth peer name veth_r1
  ip link set veth_s netns ns_sender; ip link set veth_r1 netns ns_router
  # receiver <-> router
  ip link add veth_r type veth peer name veth_r2
  ip link set veth_r netns ns_receiver; ip link set veth_r2 netns ns_router
  # router <-> sink (shared bottleneck egress veth_bn)
  ip link add veth_k type veth peer name veth_bn
  ip link set veth_k netns ns_sink; ip link set veth_bn netns ns_router

  for n in $NS_LIST; do ip -n "$n" link set lo up; done

  ip -n ns_sender addr add 10.77.1.2/24 dev veth_s
  ip -n ns_sender link set veth_s up
  ip -n ns_sender route add default via 10.77.1.1

  ip -n ns_router addr add 10.77.1.1/24 dev veth_r1; ip -n ns_router link set veth_r1 up
  ip -n ns_router addr add 10.77.2.1/24 dev veth_r2; ip -n ns_router link set veth_r2 up
  ip -n ns_router addr add 10.77.3.1/24 dev veth_bn; ip -n ns_router link set veth_bn up

  ip -n ns_receiver addr add 10.77.2.2/24 dev veth_r
  ip -n ns_receiver link set veth_r up
  ip -n ns_receiver route add default via 10.77.2.1

  ip -n ns_sink addr add 10.77.3.2/24 dev veth_k
  ip -n ns_sink link set veth_k up
  ip -n ns_sink route add default via 10.77.3.1

  ip netns exec ns_router sysctl -qw net.ipv4.ip_forward=1 net.ipv4.conf.all.forwarding=1
  for d in all veth_r1 veth_r2 veth_bn default; do
    ip netns exec ns_router sysctl -qw net.ipv4.conf.$d.rp_filter=0 2>/dev/null || true
  done

  # prove zero direct sender<->receiver forwarding: both FORWARD rules must stay at 0 packets
  ip netns exec ns_router iptables -F FORWARD
  ip netns exec ns_router iptables -P FORWARD ACCEPT
  ip netns exec ns_router iptables -A FORWARD -s 10.77.1.0/24 -d 10.77.2.0/24 -j DROP
  ip netns exec ns_router iptables -A FORWARD -s 10.77.2.0/24 -d 10.77.1.0/24 -j DROP

  # shared bottleneck queue on router egress veth_bn: netem delay (base propagation) + tbf
  ip netns exec ns_router tc qdisc del dev veth_bn root 2>/dev/null || true
  ip netns exec ns_router tc qdisc add dev veth_bn root handle 1: netem delay ${DELAY_MS}ms
  ip netns exec ns_router tc qdisc add dev veth_bn parent 1:1 handle 10: tbf rate ${RATE}mbit burst ${BURST}kbit limit ${LIMIT_KB}kb
  # return path delay (receiver -> router -> sink ACKs)
  ip netns exec ns_router tc qdisc del dev veth_r2 root 2>/dev/null || true
  ip netns exec ns_router tc qdisc add dev veth_r2 root netem delay ${DELAY_MS}ms
  # pacing qdisc on the receiver egress (required by BBR pacing)
  ip netns exec ns_receiver tc qdisc replace dev veth_r root fq
  echo "NETNS_UP limit=${LIMIT_KB}kb netem=${DELAY_MS}ms tbf=${RATE}mbit burst=${BURST}kbit"
}

DOWN() {
  for n in $NS_LIST; do ip netns del "$n" 2>/dev/null || true; done
  echo NETNS_DOWN
}

STATUS() {
  echo "== qdisc veth_bn =="; ip netns exec ns_router tc -s qdisc show dev veth_bn
  echo "== qdisc veth_r2 =="; ip netns exec ns_router tc -s qdisc show dev veth_r2
  echo "== iptables FORWARD =="; ip netns exec ns_router iptables -L FORWARD -v -n
}

case "$1" in
  up) UP ;;
  down) DOWN ;;
  status) STATUS ;;
  *) echo "usage: $0 up [limit_kb delay_ms rate_mbit burst_kbit] | down | status"; exit 1 ;;
esac
