// Preserve all unrelated edges on the captured fork. In particular a
// gate can have a second input from the previous routed reader.
void change_edge(GraphHandle graph, Node old, Node to, Node from, int port) {
  size_t count = 0;
  CUDA_CHECK(cudaGraphNodeGetDependencies(to, nullptr, nullptr, &count));
  std::vector<Node> nodes(count);
  std::vector<cudaGraphEdgeData> data(count);
  CUDA_CHECK(cudaGraphNodeGetDependencies(to, nodes.data(), data.data(), &count));
  const auto pos = std::find(nodes.begin(), nodes.end(), old) - nodes.begin();
  CHECK_REPLAY(size_t(pos) < count);
  cudaGraphEdgeData edge{};
  if (port) {
    edge.from_port = port;
    edge.type = cudaGraphDependencyTypeProgrammatic;
  }
  CUDA_CHECK(cudaGraphRemoveDependencies(graph, &old, &to, &data[pos], 1));
  CUDA_CHECK(cudaGraphAddDependencies(graph, &from, &to, &edge, 1));
}
