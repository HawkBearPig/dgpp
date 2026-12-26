/* SPDX-License-Identifier: Apache-2.0
 *
 * Marks one node's RoCE frames for the node on the far side of a four-node
 * ring, so that the card of the node in between forwards them
 * (scripts/ring4_fabric.py, docs/networking.md).
 *
 * A ConnectX-7 with RoCE enabled takes every RoCE frame it receives as its
 * own. This changes the EtherType of outgoing RoCE v2 frames between one pair
 * of IPv4 addresses from 0x0800 to 0x88b5. The card in between no longer sees
 * RoCE: a tc rule matches 0x88b5, puts 0x0800 back and sends the frame out of
 * its other port. IP, UDP and InfiniBand headers and the payload never change.
 *
 * The rule lives as long as this process. Needs CAP_NET_RAW.
 *
 * Adapted from SparkRing by way of spark-ds41f; see NOTICE.
 */
#define _POSIX_C_SOURCE 200809L
#include <arpa/inet.h>
#include <infiniband/mlx5_api.h>
#include <infiniband/mlx5dv.h>
#include <infiniband/verbs.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <unistd.h>

enum { kMatchBytes = 0x180 };

/* Match `bytes` of `value` at `offset` of fte_match_set_lyr_2_4 (mlx5_ifc.h). */
static void match(struct mlx5dv_flow_match_parameters *mask, struct mlx5dv_flow_match_parameters *want,
                  size_t offset, const void *value, size_t bytes) {
  memset((uint8_t *)mask->match_buf + offset, 0xff, bytes);
  memcpy((uint8_t *)want->match_buf + offset, value, bytes);
}

int main(int argc, char **argv) {
  struct in_addr src, dst;
  if (argc != 4 || inet_pton(AF_INET, argv[2], &src) != 1 || inet_pton(AF_INET, argv[3], &dst) != 1) {
    fprintf(stderr, "usage: roce_marker RDMA_DEVICE SOURCE_IPV4 DESTINATION_IPV4\n");
    return 2;
  }
  /* Block the stop signals before announcing readiness, so none is missed. */
  sigset_t stop;
  sigemptyset(&stop);
  sigaddset(&stop, SIGTERM);
  sigaddset(&stop, SIGINT);
  const pid_t parent = getppid();
  if (sigprocmask(SIG_BLOCK, &stop, NULL) || prctl(PR_SET_PDEATHSIG, SIGTERM) || getppid() != parent) return 1;

  int count = 0, result = 1;
  struct ibv_device **devices = ibv_get_device_list(&count);
  struct ibv_context *ctx = NULL;
  for (int i = 0; devices && i < count; i++)
    if (!strcmp(ibv_get_device_name(devices[i]), argv[1])) ctx = ibv_open_device(devices[i]);
  if (devices) ibv_free_device_list(devices);
  if (!ctx) {
    fprintf(stderr, "roce_marker: cannot open %s\n", argv[1]);
    return 1;
  }

  struct mlx5dv_flow_match_parameters *mask = calloc(1, sizeof(*mask) + kMatchBytes);
  struct mlx5dv_flow_match_parameters *want = calloc(1, sizeof(*want) + kMatchBytes);
  struct mlx5dv_flow_matcher *matcher = NULL;
  struct ibv_flow_action *modify = NULL;
  struct ibv_flow *flow = NULL;
  if (!mask || !want) goto done;
  mask->match_sz = want->match_sz = kMatchBytes;
  const uint16_t ipv4 = htons(0x0800), roce = htons(4791);
  const uint8_t udp = 17;
  match(mask, want, 6, &ipv4, 2);
  match(mask, want, 16, &udp, 1);
  match(mask, want, 30, &roce, 2);
  match(mask, want, 44, &src, 4);
  match(mask, want, 60, &dst, 4);
  struct mlx5dv_flow_matcher_attr attr = {
      .type = IBV_FLOW_ATTR_NORMAL,
      .match_criteria_enable = 1, /* outer headers */
      .match_mask = mask,
      .comp_mask = MLX5DV_FLOW_MATCHER_MASK_FT_TYPE,
      .ft_type = MLX5DV_FLOW_TABLE_TYPE_RDMA_TX,
  };
  if (!(matcher = mlx5dv_create_flow_matcher(ctx, &attr))) goto done;
  /* One SET action on the 16-bit outer EtherType (field 0x03). */
  union {
    uint64_t aligned;
    uint32_t words[2];
  } set = {.words = {htonl((1U << 28) | (0x03U << 16) | 16U), htonl(0x88b5)}};
  modify = mlx5dv_create_flow_action_modify_header(ctx, sizeof(set), &set.aligned, MLX5DV_FLOW_TABLE_TYPE_RDMA_TX);
  if (!modify) goto done;
  struct mlx5dv_flow_action_attr action = {.type = MLX5DV_FLOW_ACTION_IBV_FLOW_ACTION, .action = modify};
  if (!(flow = mlx5dv_create_flow(matcher, want, 1, &action))) goto done;

  printf("READY %s\n", argv[1]);
  fflush(stdout);
  int signal_number = 0;
  sigwait(&stop, &signal_number);
  result = 0;
done:
  if (result) perror("roce_marker");
  if (flow) ibv_destroy_flow(flow);
  if (modify) ibv_destroy_flow_action(modify);
  if (matcher) mlx5dv_destroy_flow_matcher(matcher);
  free(want);
  free(mask);
  ibv_close_device(ctx);
  return result;
}
