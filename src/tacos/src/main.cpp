/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <tacos/collective/all_gather.h>
#include <tacos/event-queue/timer.h>
#include <tacos/synthesizer/synthesizer.h>
#include <tacos/topology/mesh_2d.h>
#include <tacos/topology/sm_bi_2d.h>
#include <tacos/topology/partial_sm_bi_2d.h>
#include <tacos/topology/sm_uni_2d.h>
#include <tacos/topology/sm_uni_2d_rs.h>
#include <tacos/topology/sm_alter_even_2d.h>
#include <tacos/topology/partial_sm_alter_even_2d.h>
#include <tacos/topology/sm_alter_odd_2d.h>
#include <tacos/topology/folded_torus.h>
#include <tacos/topology/butterfly.h>
#include <tacos/topology/cmesh.h>
#include <tacos/topology/kite.h>
#include <tacos/topology/kite_medium.h>
#include <tacos/writer/csv_writer.h>
#include <tacos/writer/synthesis_result.h>

using namespace tacos;

namespace {

struct Options {
    std::string topology_name = "mesh";
    int total_nodes = 16;
    bool verbose = true;
    double bandwidth = 100.0;
    double latency = 0.0;
    double bandwidth_low = 100.0;
    double latency_low = 0.0;
    double bandwidth_high = 66.0;
    double latency_high = 0.0;
};

void printHelp(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n";
    std::cout << "Options:\n";
    std::cout << "  --topology <name>    mesh|sm_bi|sm_alter|partial_sm_bi|partial_sm_alter|folded_torus|butterfly|cmesh|kite|kite_medium\n";
    std::cout << "  --nodes <N>          Total node count (must be a perfect square)\n";
    std::cout << "  --verbose <0|1>      Print per-event synthesis logs (default: 1)\n";
    std::cout << "  --bandwidth <GB/s>   Bandwidth for non-folded-torus topologies (default: 100)\n";
    std::cout << "  --latency <ns>       Latency for non-folded-torus topologies (default: 0)\n";
    std::cout << "  --help               Print this message\n";
}

Options parseArgs(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto requireValue = [&](const std::string& flag) {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for " + flag);
            }
            return std::string(argv[++i]);
        };

        if (arg == "--help" || arg == "-h") {
            printHelp(argv[0]);
            std::exit(0);
        } else if (arg == "--topology") {
            options.topology_name = requireValue(arg);
        } else if (arg == "--nodes") {
            options.total_nodes = std::stoi(requireValue(arg));
        } else if (arg == "--verbose") {
            options.verbose = std::stoi(requireValue(arg)) != 0;
        } else if (arg == "--bandwidth") {
            options.bandwidth = std::stod(requireValue(arg));
        } else if (arg == "--latency") {
            options.latency = std::stod(requireValue(arg));
        } else {
            throw std::invalid_argument("Unknown flag: " + arg);
        }
    }
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    const auto options = parseArgs(argc, argv);

    const auto per_dim_nodes = static_cast<int>(std::sqrt(options.total_nodes));
    if (per_dim_nodes * per_dim_nodes != options.total_nodes) {
        throw std::invalid_argument("--nodes must be a perfect square");
    }

    std::filesystem::create_directories("results");

    // set print precision
    fixed(std::cout);
    std::cout.precision(2);

    // print header
    std::cout << "[TACOS]" << std::endl;
    std::cout << std::endl;

    // construct a topology
    const auto width = per_dim_nodes;
    const auto height = per_dim_nodes;

    std::shared_ptr<Topology> topology;
    if (options.topology_name == "mesh") {
        topology = std::make_shared<Mesh2D>(width, height, options.latency, options.bandwidth);
    } else if (options.topology_name == "sm_bi") {
        topology = std::make_shared<SM_Bi_2D>(width, height, options.latency, options.bandwidth);
    } else if (options.topology_name == "sm_alter") {
        if (per_dim_nodes % 2 == 0) {
            topology = std::make_shared<SM_Alter_Even_2D>(width, height, options.latency, options.bandwidth);
        } else {
            topology = std::make_shared<SM_Alter_Odd_2D>(width, height, options.latency, options.bandwidth);
        }
    } else if (options.topology_name == "partial_sm_bi") {
        topology = std::make_shared<Partial_SM_Bi_2D>(width, height, options.latency, options.bandwidth);
    } else if (options.topology_name == "partial_sm_alter") {
        topology = std::make_shared<Partial_SM_Alter_Even_2D>(width, height, options.latency, options.bandwidth);
    } else if (options.topology_name == "folded_torus") {
        topology = std::make_shared<FoldedTorus>(
            width,
            height,
            options.latency_high,
            options.bandwidth_high,
            options.latency_low,
            options.bandwidth_low);
    } else if (options.topology_name == "butterfly") {
        topology = std::make_shared<Butterfly>(width, height, options.latency, options.bandwidth);
    } else if (options.topology_name == "cmesh") {
        topology = std::make_shared<CMesh>(width, height, options.latency, options.bandwidth);
    } else if (options.topology_name == "kite") {
        topology = std::make_shared<Kite>(width, height, options.latency, options.bandwidth);
    } else if (options.topology_name == "kite_medium") {
        topology = std::make_shared<KiteMedium>(width, height, options.latency, options.bandwidth);
    } else {
        throw std::invalid_argument("Unsupported topology: " + options.topology_name);
    }

    const auto npusCount = topology->getNpusCount();

    std::cout << "[Topology Information]" << std::endl;
    std::cout << "\t- Topology: " << options.topology_name << std::endl;
    std::cout << "\t- NPUs Count: " << npusCount << std::endl;
    std::cout << std::endl;

    // target collective
    const auto chunkSize = 1'048'576;  // B
    const auto initChunksPerNpu = 4;

    const auto collective = std::make_shared<AllGather>(npusCount, chunkSize, initChunksPerNpu);
    const auto chunksCount = collective->getChunksCount();

    std::cout << "[Collective Information]" << std::endl;
    const auto chunkSizeMB = chunkSize / (1 << 20);
    std::cout << "\t- Chunks Count: " << chunksCount << std::endl;
    std::cout << "\t- Chunk Size: " << chunkSize << " B";
    std::cout << " (" << chunkSizeMB << " MB)" << std::endl;
    std::cout << std::endl;

    // instantiate synthesizer
    auto synthesizer = Synthesizer(topology, collective, options.total_nodes, options.topology_name, options.verbose);

    // create timer
    auto timer = Timer();

    // synthesize collective algorithm
    std::cout << "[Synthesis Process]" << std::endl;

    timer.start();
    const auto synthesisResult = synthesizer.synthesize();
    timer.stop();

    std::cout << std::endl;

    // print result
    std::cout << "[Synthesis Result]" << std::endl;

    const auto elapsedTimeUSec = timer.elapsedTime();
    const auto elapsedTimeSec = elapsedTimeUSec / 1e6;
    std::cout << "\t- Time to solve: " << elapsedTimeUSec << " us";
    std::cout << " (" << elapsedTimeSec << " s)" << std::endl;

    const auto collectiveTimePS = synthesisResult.getCollectiveTime();
    const auto collectiveTimeUSec = collectiveTimePS / 1.0e6;
    std::cout << "\t- Synthesized Collective Time: " << collectiveTimePS << " ps";
    std::cout << " (" << collectiveTimeUSec << " us)" << std::endl;
    std::cout << std::endl;

    // write results to file
    std::cout << "[Synthesis Result Dump]" << std::endl;
    const auto csvWriter = CsvWriter(topology, collective, synthesisResult);
    std::string csvFilename = "tacos_" + std::to_string(options.total_nodes) + "_" + options.topology_name + ".csv";
    csvWriter.write(csvFilename);

    std::cout << std::endl;

    // terminate
    std::cout << "[TACOS] Done!" << std::endl;
    return 0;
}
