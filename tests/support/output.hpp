#pragma once

/**
 * @file output.hpp
 * @brief What the library prints, captured for a check or kept out of the test log.
 *
 * Shared by both test executables, so it includes nothing of the library.
 */

#include <iostream>
#include <sstream>
#include <string>

namespace odetest {

/// @brief Redirects std::cout into a string for its lifetime.
class CaptureCout {
public:
    CaptureCout() : previous_(std::cout.rdbuf(buffer_.rdbuf())) {}
    ~CaptureCout(){ std::cout.rdbuf(previous_); }
    CaptureCout(const CaptureCout&) = delete;
    CaptureCout& operator=(const CaptureCout&) = delete;

    std::string str() const { return buffer_.str(); }

private:
    std::ostringstream buffer_;
    std::streambuf* previous_;
};

} // namespace odetest
