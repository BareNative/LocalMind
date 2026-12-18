// LocalMind - the runner of the scenarios (webfront::bdd, see docs/adr/0006-tests-bdd-de-webfront.md).
#include <webfront/testing/bdd/Runner.hpp>

int main(int argc, char** argv) { return webfront::bdd::run(argc, argv); }
