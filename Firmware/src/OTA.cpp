#include <WiFi.h>

#include <ArduinoOTA.h>
#include "OTA.h"
// WiFi credentials live in include/secrets.h (not in git), see include/secrets.h.example
#include "secrets.h"

const char* ssid = STASSID;
const char* password = STAPSK;
  
#define WIFI_CONNECTION_TIMEOUT_MS  2000

#include <WiFiMulti.h>

WiFiMulti wifiMulti;

void setup_WIFI() {

    report_networks();
  
    WiFi.mode(WIFI_STA);
    WiFi.disconnect();

    wifiMulti.addAP(STASSID, STAPSK);
#ifdef STASSID2
    wifiMulti.addAP(STASSID2, STAPSK2);
#endif

    Serial.println("Connecting Wifi...");
    int stat = wifiMulti.run(WIFI_CONNECTION_TIMEOUT_MS) ;
    Serial.print("Status: ");
    Serial.println(stat);
    if(stat == WL_CONNECTED) {
        Serial.println("");
        Serial.println("WiFi connected");
        Serial.println("IP address: ");
        Serial.println(WiFi.localIP());
    } else {
      Serial.println("WiFi connection failed !!");
    }

}


void report_networks() {
  // WiFi.scanNetworks will return the number of networks found
  int n = WiFi.scanNetworks();
  Serial.println("scan done");
  if (n == 0) {
      Serial.println("no networks found");
  } 
  else {
    Serial.print(n);
    Serial.println(" networks found");
    for (int i = 0; i < n; ++i) {
      // Print SSID and RSSI for each network found
      Serial.print(i + 1);
      Serial.print(": ");
      Serial.print(WiFi.SSID(i));
      Serial.print(" (");
      Serial.print(WiFi.RSSI(i));
      Serial.print(")");
      Serial.println((WiFi.encryptionType(i) == WIFI_AUTH_OPEN)?" ":"*");
      delay(10);
    }
  }
} // void report_networks() {


void setup_OTA() {

/*
  WiFi.persistent(true);
  WiFi.mode(WIFI_STA);
  WiFi.begin(ssid, password);
  while (WiFi.waitForConnectResult() != WL_CONNECTED) {
    Serial.println("Connection Failed! Rebooting...");
    delay(5000);
    ESP.restart();
  }
*/
  setup_WIFI();

  // Port defaults to 3232
  // ArduinoOTA.setPort(3232);

  // Hostname defaults to esp3232-[MAC]
  ArduinoOTA.setHostname("Simple6DSpaceKnob");

  // No authentication by default
  // ArduinoOTA.setPassword("admin");

  // Password can be set with it's md5 value as well
  // MD5(admin) = 21232f297a57a5a743894a0e4a801fc3
  // ArduinoOTA.setPasswordHash("21232f297a57a5a743894a0e4a801fc3");

  ArduinoOTA
    .onStart([]() {
      String type;
      if (ArduinoOTA.getCommand() == U_FLASH)
        type = "sketch";
      else // U_SPIFFS
        type = "filesystem";

      // NOTE: if updating SPIFFS this would be the place to unmount SPIFFS using SPIFFS.end()
      Serial.println("Start updating " + type);
    })
    .onEnd([]() {
      Serial.println("\nEnd");
    })
    .onProgress([](unsigned int progress, unsigned int total) {
      Serial.printf("Progress: %u%%\r", (progress / (total / 100)));
    })
    .onError([](ota_error_t error) {
      Serial.printf("Error[%u]: ", error);
      if (error == OTA_AUTH_ERROR) Serial.println("Auth Failed");
      else if (error == OTA_BEGIN_ERROR) Serial.println("Begin Failed");
      else if (error == OTA_CONNECT_ERROR) Serial.println("Connect Failed");
      else if (error == OTA_RECEIVE_ERROR) Serial.println("Receive Failed");
      else if (error == OTA_END_ERROR) Serial.println("End Failed");
    });

  ArduinoOTA.begin();

  Serial.println("Ready");
  Serial.print("IP address: ");
  Serial.println(WiFi.localIP());
  Serial.print("RSSI: ");
  Serial.println( WiFi.RSSI() );

}

long con_check_time = millis();
#define WIFI_CONNECTION_CHECK_TIME 4000


void WIFI_getStatus();
void WIFI_printStatus();


void loop_WIFI() {
    if ((millis() - con_check_time) <  WIFI_CONNECTION_CHECK_TIME) return;
    Serial.println("Check Wifi STatus");
    con_check_time = millis();

    int stat = WiFi.status();
    //int stat = wifiMulti.run(WIFI_CONNECTION_TIMEOUT_MS) ;
    // ToDo: switch
    if(stat != WL_CONNECTED) {
        Serial.println("WiFi not connected!");
    } else {
      Serial.print("WiFi connected - ");
      Serial.print("IP: ");
      Serial.print(WiFi.localIP());      
      Serial.print(" @ ");
      Serial.print(WiFi.SSID());
      Serial.print(" RSSI=");
      Serial.println(WiFi.RSSI());
    }
}

void loop_OTA() {
  loop_WIFI();
  ArduinoOTA.handle();
}

#include "defines.h"

// Set web server port number to 80
WiFiServer server(80);

String header;   // Variable to store the HTTP request

// Current time
unsigned long currentTime = millis();
// Previous time
unsigned long previousTime = 0; 
// Define timeout time in milliseconds (example: 2000ms = 2s)
const long timeoutTime = 2000;


void setup_Web() {
  server.begin();
} 

void loop_Web() {
 WiFiClient client = server.available();   // Listen for incoming clients

  if (client) {                             // If a new client connects,
    currentTime = millis();
    previousTime = currentTime;
    Serial.println("New Client.");          // print a message out in the serial port
    String currentLine = "";                // make a String to hold incoming data from the client
    while (client.connected() && currentTime - previousTime <= timeoutTime) {  // loop while the client's connected
      currentTime = millis();
      if (client.available()) {             // if there's bytes to read from the client,
        char c = client.read();             // read a byte, then
        Serial.write(c);                    // print it out the serial monitor
        header += c;
        if (c == '\n') {                    // if the byte is a newline character
          // if the current line is blank, you got two newline characters in a row.
          // that's the end of the client HTTP request, so send a response:
          if (currentLine.length() == 0) {
            // HTTP headers always start with a response code (e.g. HTTP/1.1 200 OK)
            // and a content-type so the client knows what's coming, then a blank line:
            client.println("HTTP/1.1 200 OK");
            client.println("Content-type:text/html");
            client.println("Connection: close");
            client.println("Refresh: 1");
            client.println();
            
            // Display the HTML web page
            client.println("<!DOCTYPE html><html>");
            client.println("<head><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">");
            client.println("<link rel=\"icon\" href=\"data:,\">");
            // CSS to style the on/off buttons 
            // Feel free to change the background-color and font-size attributes to fit your preferences
            client.println("<style>html { font-family: Helvetica; display: inline-block; margin: 0px auto; text-align: center;}");
            client.println(".button { background-color: #4CAF50; border: none; color: white; padding: 16px 40px;");
            client.println("text-decoration: none; font-size: 30px; margin: 2px; cursor: pointer;}");
            client.println(".button2 {background-color: #555555;}</style></head>");
            
            // Web Page Heading
            client.println("<body><h1>ESP32 Web Server</h1>");
            
            uint16_t v = analogRead(PIN_BAT_MON);
            client.print("voltage:  ");
            client.print(v);
            client.println("LSB <br>");

            client.println("</body></html>");
            
            // The HTTP response ends with another blank line
            client.println();
            // Break out of the while loop
            break;
          } else { // if you got a newline, then clear currentLine
            currentLine = "";
          }
        } else if (c != '\r') {  // if you got anything else but a carriage return character,
          currentLine += c;      // add it to the end of the currentLine
        }
      }
    }
    // Clear the header variable
    header = "";
    // Close the connection
    client.stop();
    Serial.println("Client disconnected.");
    Serial.println("");
  }


}
