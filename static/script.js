function showWeather() {

    let location = document.querySelector("input").value;

    alert(
        "Location : " + location +
        "\n\nCurrent Weather : Sunny ☀️" +
        "\n\nAfter 30 Minutes : Cloudy ☁️" +
        "\n\nImportant Notice : Carry an Umbrella ☂️"
    );

}