// Internal shared C API definitions between core/c_api.cpp and riichi/session_c_api.cpp.
#pragma once

#include "mikiri/core/model.hpp"
#include "mikiri/core/runtime.hpp"

#include <memory>
#include <string>

struct mikiri_model_t {
    std::shared_ptr<const mikiri::MikiriModel> model;
    mikiri::MikiriRunner runner;
    explicit mikiri_model_t(std::shared_ptr<const mikiri::MikiriModel> m)
        : model(std::move(m)), runner(model) {}
};

namespace mikiri {

void clear_last_error();
void set_last_error(const std::string& msg);

}  // namespace mikiri
