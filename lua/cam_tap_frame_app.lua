local data = require('data.min')
local code = require('code.min')
local camera = require('camera.min')
local tap = require('tap.min')

TAP_SUBS_MSG = 0x10
CAPTURE_SETTINGS_MSG = 0x0d

data.parsers[TAP_SUBS_MSG] = code.parse_code
data.parsers[CAPTURE_SETTINGS_MSG] = camera.parse_capture_settings

local function clear_display()
    frame.display.text(" ", 1, 1)
    frame.display.show()
    frame.sleep(0.02)
end

local function show_flash()
    frame.display.bitmap(241, 191, 160, 2, 0, string.rep("\xFF", 400))
    frame.display.bitmap(311, 121, 20, 2, 0, string.rep("\xFF", 400))
    frame.display.show()
    frame.sleep(0.02)
end

print("BOOT cam_tap_frame_app")
frame.display.text("App started", 1, 1)
frame.display.show()

while true do
    local ok, err = pcall(function()
        local items_ready = data.process_raw_items()

        if items_ready > 0 then
            -- Tap subscription toggle
            if data.app_data[TAP_SUBS_MSG] ~= nil then
                if data.app_data[TAP_SUBS_MSG].value == 1 then
                    frame.imu.tap_callback(tap.send_tap)
                    frame.display.text("Taps ON", 1, 1)
                    frame.display.show()
                else
                    frame.imu.tap_callback(nil)
                    frame.display.text("Taps OFF", 1, 1)
                    frame.display.show()
                end
                data.app_data[TAP_SUBS_MSG] = nil
            end

            -- Capture request
            if data.app_data[CAPTURE_SETTINGS_MSG] ~= nil then
                show_flash()
                local ok2, err2 = pcall(camera.capture_and_send, data.app_data[CAPTURE_SETTINGS_MSG])
                clear_display()
                if ok2 == false then
                    print(err2)
                end
                data.app_data[CAPTURE_SETTINGS_MSG] = nil
            end
        end

        frame.sleep(0.01)
    end)

    if ok == false then
        print(err)
        frame.display.text("ERR", 1, 1)
        frame.display.show()
        break
    end
end