#include "tools/opencv_worker_guard.hpp"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using Guard = tools::OpenCVWorkerGuard;
using Clock = std::chrono::steady_clock;
void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
void pixels() {
    cv::Mat raw(1080,1440,CV_8UC1);cv::RNG random(20261204);random.fill(raw,cv::RNG::UNIFORM,0,256);
    cv::Mat reference,guarded,small_reference,small_guarded,rgb_reference,rgb_guarded,gray_reference,gray_guarded;
    cv::cvtColor(raw,reference,cv::COLOR_BayerBG2BGR);
    {Guard g;require(bool(g),"Vision guard was denied");cv::cvtColor(raw,guarded,cv::COLOR_BayerBG2BGR);}
    require(cv::norm(reference,guarded,cv::NORM_INF)==0,"Demosaic pixels changed");
    cv::resize(reference,small_reference,{640,480});
    {Guard g;cv::resize(guarded,small_guarded,{640,480});}
    require(cv::norm(small_reference,small_guarded,cv::NORM_INF)==0,"Resize pixels changed");
    cv::cvtColor(small_reference,rgb_reference,cv::COLOR_BGR2RGB);
    {Guard g;cv::cvtColor(small_guarded,rgb_guarded,cv::COLOR_BGR2RGB);}
    require(cv::norm(rgb_reference,rgb_guarded,cv::NORM_INF)==0,"RGB input pixels changed");
    cv::cvtColor(reference,gray_reference,cv::COLOR_BGR2GRAY);
    {Guard g;cv::cvtColor(guarded,gray_guarded,cv::COLOR_BGR2GRAY);}
    require(cv::norm(gray_reference,gray_guarded,cv::NORM_INF)==0,"Classifier gray pixels changed");
    cv::Mat lut(1,256,CV_8UC1),display_reference,display_guarded;
    for(int i=0;i<256;++i)lut.at<unsigned char>(i)=static_cast<unsigned char>(255-i);
    cv::LUT(reference,lut,display_reference);
    {Guard g(Guard::Policy::Try);require(bool(g),"Idle GUI guard was denied");cv::LUT(guarded,lut,display_guarded);}
    require(cv::norm(display_reference,display_guarded,cv::NORM_INF)==0,"LUT pixels changed");
}
void fifo() {
    constexpr int workers=8;
    std::atomic<int> active{0},completed{0};std::mutex order_mutex;std::vector<int> order;
    auto initial=std::make_unique<Guard>();
    {Guard gui(Guard::Policy::Try);require(!gui,"GUI entered a busy vision stage");}
    std::vector<std::thread> threads;
    for(int id=0;id<workers;++id) {
        threads.emplace_back([&,id] {
            Guard g;require(bool(g),"Vision work did not acquire guard");
            require(active.fetch_add(1)==0,"OpenCV pixel stages overlapped");
            {std::lock_guard<std::mutex> lock(order_mutex);order.push_back(id);}
            std::this_thread::yield();--active;++completed;
        });
        const auto deadline=Clock::now()+std::chrono::seconds(2);
        bool enqueued=false;
        while(Clock::now()<deadline) {
            {auto& gate=tools::detail::opencv_worker_gate();std::lock_guard<std::mutex> lock(gate.mutex);enqueued=gate.next_ticket>=static_cast<std::uint64_t>(id+2);}
            if(enqueued)break;
            std::this_thread::yield();
        }
        require(enqueued,"Vision work did not queue before deadline");
    }
    initial.reset();
    const auto deadline=Clock::now()+std::chrono::seconds(3);
    while(completed<workers&&Clock::now()<deadline) {
        Guard gui(Guard::Policy::Try);
        if(gui)require(completed==workers,"GUI jumped ahead of queued vision work");
        std::this_thread::yield();
    }
    for(auto& thread:threads)thread.join();
    require(completed==workers,"Queued vision work starved");
    for(int id=0;id<workers;++id)require(order[id]==id,"Vision ticket FIFO order changed");
    {Guard gui(Guard::Policy::Try);require(bool(gui),"Idle GUI did not acquire guard");}
}
void disabled() {
    Guard first;
    std::atomic<bool> acquired{false};
    std::thread other([&]{Guard second;acquired=bool(second);});other.join();
    require(acquired,"Disabled guard blocked a second worker");
    Guard gui(Guard::Policy::Try);require(bool(gui),"Disabled GUI guard blocked rendering");
}
int main(int argc,char** argv) {
    try {
        const bool off=argc>1&&std::string(argv[1])=="disabled";
        if(off)::unsetenv("AX650_CV_SERIALIZE");else ::setenv("AX650_CV_SERIALIZE","1",1);
        cv::setNumThreads(8);
        if(off)disabled();else fifo();
        pixels();
        std::cout<<"PASS OpenCV worker guard "<<(off?"disabled no-op":"FIFO/GUI priority")<<" and identical pixel operations\n";
        return 0;
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
