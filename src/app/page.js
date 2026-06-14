"use client";

import Head from "next/head";
import { useState, useRef, useEffect } from "react";
import emailjs from "@emailjs/browser";

const EMAILJS_SERVICE_ID = "service_d2i0s2d";
const EMAILJS_TEMPLATE_ID = "template_nfz421d";
const EMAILJS_PUBLIC_KEY = "M9unvaxQvQemQgvdK";

export default function Home() {
  const [darkMode, setDarkMode] = useState(false);
  const [formStatus, setFormStatus] = useState("idle"); // idle | sending | success | error
  const formRef = useRef(null);

  useEffect(() => {
    emailjs.init(EMAILJS_PUBLIC_KEY);
  }, []);

  const sendEmail = async (e) => {
    e.preventDefault();
    setFormStatus("sending");

    const form = formRef.current;
    const templateParams = {
      from_name: form.from_name.value,
      from_email: form.from_email.value,
      subject: form.subject.value,
      message: form.message.value,
    };

    try {
      await emailjs.send(
        EMAILJS_SERVICE_ID,
        EMAILJS_TEMPLATE_ID,
        templateParams,
        EMAILJS_PUBLIC_KEY
      );
      setFormStatus("success");
      formRef.current.reset();
    } catch (err) {
      console.error("EmailJS error:", err.text || err);
      setFormStatus("error");
    }
  };

  return (
    <>
      <Head>
        <title>Shams Tabraiz | Portfolio</title>
        <link rel="manifest" href="/manifest.json" />
        <meta name="theme-color" content="#3b82f6" />
        <meta name="mobile-web-app-capable" content="yes" />
        <meta name="apple-mobile-web-app-capable" content="yes" />
        <meta name="apple-mobile-web-app-status-bar-style" content="default" />
        <link rel="apple-touch-icon" href="/icon-192x192.png" />
      </Head>

      <main className={`${darkMode ? "dark" : ""} min-h-screen bg-gradient-to-br from-blue-100 via-purple-100 to-blue-300 dark:from-gray-900 dark:via-gray-800 dark:to-gray-900 text-gray-800 dark:text-white transition-colors duration-500 relative overflow-x-hidden`}>
        {/* Navigation */}
        <nav className="flex justify-between items-center px-8 py-5 shadow-2xl bg-white/70 dark:bg-gray-900/70 backdrop-blur-xl rounded-b-2xl sticky top-0 z-30 border-b border-blue-100 dark:border-blue-900">
          <h1 className="text-3xl font-extrabold tracking-tight text-blue-700 dark:text-blue-400 flex items-center gap-2">
            <span className="inline-block animate-spin-slow">
              <svg width="28" height="28" fill="none" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10" stroke="#3b82f6" strokeWidth="2" opacity="0.3"/><path d="M12 2a10 10 0 0 1 10 10" stroke="#3b82f6" strokeWidth="2"/></svg>
            </span>
            Shams Tabraiz
          </h1>
          <ul className="flex gap-6 font-semibold text-lg">
            <li><a href="#about" className="hover:text-blue-500 transition">About</a></li>
            <li><a href="#projects" className="hover:text-blue-500 transition">Projects</a></li>
            <li><a href="#bots" className="hover:text-blue-500 transition">Bots</a></li>
            <li><a href="#contact" className="hover:text-blue-500 transition">Contact</a></li>
          </ul>
          <button
            onClick={() => setDarkMode(!darkMode)}
            className="ml-4 px-4 py-2 rounded-full bg-gradient-to-r from-blue-400 to-purple-400 dark:from-blue-700 dark:to-purple-700 text-white shadow-lg hover:scale-105 transition font-bold border-2 border-blue-200 dark:border-blue-800"
          >
            {darkMode ? "Light Mode" : "Dark Mode"}
          </button>
        </nav>

        {/* Hero Section */}
        <section className="flex flex-col items-center justify-center text-center py-32 px-4 bg-gradient-to-br from-blue-400/40 via-purple-300/30 to-blue-100/40 dark:from-blue-900/40 dark:via-purple-900/30 dark:to-gray-900/40 rounded-3xl shadow-2xl mt-8 mb-16 relative overflow-hidden">
          <div className="absolute inset-0 pointer-events-none">
            <div className="absolute top-0 left-1/2 w-96 h-96 bg-gradient-to-br from-blue-400 via-purple-400 to-blue-100 opacity-30 rounded-full blur-3xl animate-pulse-slow -translate-x-1/2"></div>
          </div>
          <img src="/avatar.png" alt="Shams Tabraiz" className="w-32 h-32 rounded-full border-4 border-blue-500 shadow-2xl mb-6 bg-white/60 dark:bg-gray-800/60 object-cover" />
          <h2 className="text-5xl font-extrabold mb-4 text-blue-700 dark:text-blue-300 drop-shadow">Building Tomorrow's Solutions, Code by Code</h2>
          <p className="text-xl max-w-2xl mb-8 text-gray-700 dark:text-gray-300">
            Software Engineer | Bot Developer | Automation Enthusiast
          </p>
          <div className="flex gap-6">
            <a href="#projects" className="bg-gradient-to-r from-blue-600 to-purple-600 text-white px-8 py-3 rounded-full shadow-xl hover:scale-105 transition text-lg font-bold animate-bounce">View Projects</a>
            <a href="/Shams-Resume.pdf" download className="border-2 border-blue-600 text-blue-600 px-8 py-3 rounded-full hover:bg-blue-100 dark:hover:bg-blue-900 transition text-lg font-bold shadow-xl">Download Resume</a>
          </div>
        </section>

        {/* Divider */}
        <div className="w-full flex justify-center mb-16">
          <div className="h-1 w-32 bg-gradient-to-r from-blue-400 via-blue-600 to-blue-400 rounded-full"></div>
        </div>

        {/* About Me */}
        <section id="about" className="py-20 px-6 bg-white/60 dark:bg-gray-900/60 rounded-2xl shadow-2xl mb-16 backdrop-blur-xl border border-blue-100 dark:border-blue-900">
          <div className="max-w-3xl mx-auto text-center">
            <h3 className="text-4xl font-extrabold mb-6 text-blue-700 dark:text-blue-400">About Me</h3>
            <p className="mb-4 text-lg">
              Hello, I'm <span className="font-bold text-blue-600 dark:text-blue-300">Shams Tabraiz</span>, a passionate software engineer specializing in building intelligent bots, streamlining automation solutions, and crafting dynamic web applications.
            </p>
            <p className="mb-8 text-lg">
              With a deep enthusiasm for technology and a knack for problem-solving, I transform complex challenges into innovative, efficient, and scalable systems that empower users and businesses.
            </p>
            <h4 className="text-2xl font-semibold mb-3 text-blue-600 dark:text-blue-300">Skills & Tools:</h4>
            <div className="flex flex-wrap gap-4 justify-center text-base">
              <span className="flex items-center gap-2 bg-blue-100 dark:bg-blue-900 text-blue-700 dark:text-blue-200 px-4 py-2 rounded-full shadow"><i className="fa-brands fa-html5 text-orange-500"></i>HTML</span>
              <span className="flex items-center gap-2 bg-blue-100 dark:bg-blue-900 text-blue-700 dark:text-blue-200 px-4 py-2 rounded-full shadow"><i className="fa-brands fa-css3-alt text-blue-500"></i>CSS</span>
              <span className="flex items-center gap-2 bg-blue-100 dark:bg-blue-900 text-blue-700 dark:text-blue-200 px-4 py-2 rounded-full shadow"><i className="fa-brands fa-js text-yellow-400"></i>JavaScript</span>
              <span className="flex items-center gap-2 bg-blue-100 dark:bg-blue-900 text-blue-700 dark:text-blue-200 px-4 py-2 rounded-full shadow"><i className="fa-brands fa-python text-blue-400"></i>Python</span>
              <span className="flex items-center gap-2 bg-blue-100 dark:bg-blue-900 text-blue-700 dark:text-blue-200 px-4 py-2 rounded-full shadow"><i className="fa-brands fa-django text-green-600"></i>Django</span>
              <span className="flex items-center gap-2 bg-blue-100 dark:bg-blue-900 text-blue-700 dark:text-blue-200 px-4 py-2 rounded-full shadow"><i className="fa-brands fa-css3 text-teal-400"></i>Tailwind CSS</span>
              <span className="flex items-center gap-2 bg-blue-100 dark:bg-blue-900 text-blue-700 dark:text-blue-200 px-4 py-2 rounded-full shadow"><i className="fa-brands fa-node-js text-green-500"></i>Node.js</span>
              <span className="flex items-center gap-2 bg-blue-100 dark:bg-blue-900 text-blue-700 dark:text-blue-200 px-4 py-2 rounded-full shadow"><i className="fa-solid fa-database text-purple-500"></i>MongoDB</span>
              <span className="flex items-center gap-2 bg-blue-100 dark:bg-blue-900 text-blue-700 dark:text-blue-200 px-4 py-2 rounded-full shadow"><i className="fa-solid fa-database text-blue-500"></i>SQL</span>
              <span className="flex items-center gap-2 bg-blue-100 dark:bg-blue-900 text-blue-700 dark:text-blue-200 px-4 py-2 rounded-full shadow"><i className="fa-solid fa-robot text-pink-500"></i>Bot Development</span>
              <span className="flex items-center gap-2 bg-blue-100 dark:bg-blue-900 text-blue-700 dark:text-blue-200 px-4 py-2 rounded-full shadow"><i className="fa-solid fa-gears text-gray-500"></i>Automation</span>
            </div>
          </div>
        </section>

        {/* Divider */}
        <div className="w-full flex justify-center mb-16">
          <div className="h-1 w-32 bg-gradient-to-r from-blue-400 via-blue-600 to-blue-400 rounded-full"></div>
        </div>

        {/* Projects */}
        <section id="projects" className="py-20 px-6">
          <div className="max-w-5xl mx-auto text-center">
            <h3 className="text-4xl font-extrabold mb-10 text-blue-700 dark:text-blue-400">Projects</h3>
            <div className="grid md:grid-cols-2 gap-10">
              <div className="p-8 rounded-2xl shadow-2xl bg-white/70 dark:bg-gray-900/70 border border-blue-100 dark:border-blue-900 hover:scale-105 transition-transform duration-300 backdrop-blur-xl group relative overflow-hidden">
                <div className="absolute top-0 left-0 w-full h-full bg-gradient-to-br from-blue-400/10 via-purple-400/10 to-blue-100/10 opacity-0 group-hover:opacity-100 transition duration-500 z-0"></div>
                <h4 className="text-2xl font-bold mb-3 text-blue-600 dark:text-blue-300 relative z-10">Power Pixel</h4>
                <p className="text-lg text-gray-700 dark:text-gray-300 relative z-10">
                  Power Pixel is an innovative web application that automates media workflows and enhances user experiences through intelligent bot-driven solutions.
                </p>
              </div>
              <div className="p-8 rounded-2xl shadow-2xl bg-white/70 dark:bg-gray-900/70 border border-blue-100 dark:border-blue-900 hover:scale-105 transition-transform duration-300 backdrop-blur-xl group relative overflow-hidden">
                <div className="absolute top-0 left-0 w-full h-full bg-gradient-to-br from-purple-400/10 via-blue-400/10 to-blue-100/10 opacity-0 group-hover:opacity-100 transition duration-500 z-0"></div>
                <h4 className="text-2xl font-bold mb-3 text-blue-600 dark:text-blue-300 relative z-10">Client Ramp</h4>
                <p className="text-lg text-gray-700 dark:text-gray-300 relative z-10">
                  Client Ramp is a dynamic web-based platform designed to streamline project management and client relationships for B2B industries.
                </p>
              </div>
            </div>
          </div>
        </section>

        {/* Divider */}
        <div className="w-full flex justify-center mb-16">
          <div className="h-1 w-32 bg-gradient-to-r from-blue-400 via-blue-600 to-blue-400 rounded-full"></div>
        </div>

        {/* Bots & Automation */}
        <section id="bots" className="py-20 px-6 bg-white/60 dark:bg-gray-900/60 rounded-2xl shadow-2xl mb-16 backdrop-blur-xl border border-blue-100 dark:border-blue-900">
          <div className="max-w-4xl mx-auto text-center">
            <h3 className="text-4xl font-extrabold mb-10 text-blue-700 dark:text-blue-400">Bots & Automation</h3>
            <div className="p-8 rounded-2xl shadow-2xl bg-blue-50/80 dark:bg-blue-900/80 border border-blue-200 dark:border-blue-800 flex flex-col items-center">
              <span className="text-5xl mb-4 text-blue-500 dark:text-blue-300 animate-pulse"><i className="fa-solid fa-robot"></i></span>
              <h4 className="text-2xl font-bold mb-3 text-blue-600 dark:text-blue-300">Roolbit Bot</h4>
              <p className="text-lg text-gray-700 dark:text-gray-300">
                This bot extracts business-related data like name, email, location, website presence, and more. Designed for lead generation and data automation.
              </p>
            </div>
          </div>
        </section>

        {/* Divider */}
        <div className="w-full flex justify-center mb-16">
          <div className="h-1 w-32 bg-gradient-to-r from-blue-400 via-blue-600 to-blue-400 rounded-full"></div>
        </div>

        {/* Contact */}
        <section id="contact" className="py-20 px-6 relative">
          <div className="max-w-xl mx-auto text-center">
            <h3 className="text-4xl font-extrabold mb-8 text-blue-700 dark:text-blue-400">Contact Me</h3>
            <form ref={formRef} onSubmit={sendEmail} className="space-y-6">
              <input type="text" name="from_name" placeholder="Your Name" required className="w-full p-4 border-2 border-blue-200 dark:border-blue-800 rounded-xl dark:bg-gray-900 focus:outline-none focus:ring-2 focus:ring-blue-400 transition" />
              <input type="email" name="from_email" placeholder="Your Email" required className="w-full p-4 border-2 border-blue-200 dark:border-blue-800 rounded-xl dark:bg-gray-900 focus:outline-none focus:ring-2 focus:ring-blue-400 transition" />
              <input type="text" name="subject" placeholder="Subject" required className="w-full p-4 border-2 border-blue-200 dark:border-blue-800 rounded-xl dark:bg-gray-900 focus:outline-none focus:ring-2 focus:ring-blue-400 transition" />
              <textarea name="message" placeholder="Your Message" required className="w-full p-4 border-2 border-blue-200 dark:border-blue-800 rounded-xl dark:bg-gray-900 focus:outline-none focus:ring-2 focus:ring-blue-400 transition"></textarea>
              <button
                type="submit"
                disabled={formStatus === "sending"}
                className="bg-gradient-to-r from-blue-600 to-purple-600 text-white px-8 py-3 rounded-full shadow-xl hover:scale-105 transition text-lg font-bold disabled:opacity-60 disabled:cursor-not-allowed"
              >
                {formStatus === "sending" ? "Sending..." : "Send Message"}
              </button>
              {formStatus === "success" && (
                <p className="text-green-600 dark:text-green-400 font-semibold animate-pulse">
                  ✅ Message sent successfully! I&apos;ll get back to you soon.
                </p>
              )}
              {formStatus === "error" && (
                <p className="text-red-500 dark:text-red-400 font-semibold">
                  ❌ Something went wrong. Please try again.
                </p>
              )}
            </form>
          </div>
        </section>

        {/* Floating Contact Button */}
        <a href="#contact" className="fixed bottom-8 right-8 z-50 bg-gradient-to-r from-blue-600 to-purple-600 text-white px-6 py-3 rounded-full shadow-2xl hover:scale-110 transition text-lg font-bold animate-bounce backdrop-blur-xl border-2 border-blue-200 dark:border-blue-800">Contact Me</a>

        {/* Footer */}
        <footer className="text-center py-8 text-gray-600 dark:text-gray-400">
          <div className="flex justify-center gap-6 mb-4">
            <a href="#" className="hover:text-blue-600 transition flex items-center gap-2"><i className="fa-brands fa-facebook text-blue-500"></i>Facebook</a>
            <a href="#" className="hover:text-blue-600 transition flex items-center gap-2"><i className="fa-brands fa-twitter text-blue-400"></i>Twitter</a>
            <a href="#" className="hover:text-blue-600 transition flex items-center gap-2"><i className="fa-brands fa-linkedin text-blue-700"></i>LinkedIn</a>
          </div>
          <p>&copy; 2025 Shams Tabraiz. All rights reserved.</p>
        </footer>
      </main>
    </>
  );
}
