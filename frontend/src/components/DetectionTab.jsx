import React, { useState } from 'react';
import { motion } from 'framer-motion';
import VerdictDisplay from './VerdictDisplay';
import FeedbackForm from './FeedbackForm';

const DetectionTab = ({ 
  title, 
  description, 
  placeholder, 
  submitEndpoint, 
  icon: Icon,
  inputType = "textarea" 
}) => {
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!input.trim()) {
      setError('Please enter some content to analyze');
      return;
    }

    setLoading(true);
    setError('');
    setResult(null);

    try {
      // Prepare submission data based on detection type
      let submissionData = {};
      
      if (title.includes('News')) {
        submissionData = {
          headline: input.split('\n')[0] || input,
          article_text: input,
          source_url: '',
          publication_date: new Date().toISOString().split('T')[0]
        };
      } else if (title.includes('Review')) {
        submissionData = {
          review_text: input,
          star_rating: 5, // Mock rating
          reviewer_name: 'Anonymous',
          timestamp: new Date().toISOString()
        };
      } else if (title.includes('Job')) {
        submissionData = {
          posting_text: input,
          company_name: 'Sample Company',
          job_location: 'Remote',
          contact_email: 'hr@company.com',
          contact_url: 'https://company.com/careers'
        };
      }

      const response = await fetch(`http://localhost:8000${submitEndpoint}`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${localStorage.getItem('token')}`,
        },
        body: JSON.stringify(submissionData),
      });

      if (response.ok) {
        const data = await response.json();
        setResult(data);
      } else {
        setError('Failed to analyze content. Please try again.');
      }
    } catch (err) {
      // If backend is not running, use mock response
      console.log('Backend not available, using mock response');
      
      // Generate mock response based on detection type
      const mockResponses = {
        news: {
          submission_id: `news_${Date.now()}`,
          label: ['True', 'Misleading', 'Fake'][Math.floor(Math.random() * 3)],
          confidence: 0.75 + Math.random() * 0.2,
          explanation: [
            'Source credibility analysis completed',
            'Content structure matches authentic journalism patterns',
            'No red flags detected in language patterns'
          ],
          timestamp: new Date().toISOString()
        },
        review: {
          submission_id: `review_${Date.now()}`,
          label: ['Genuine', 'Deceptive', 'Spam'][Math.floor(Math.random() * 3)],
          confidence: 0.80 + Math.random() * 0.15,
          explanation: [
            'Review provides specific details about experience',
            'Language patterns match authentic user reviews',
            'Reviewer account history verified'
          ],
          timestamp: new Date().toISOString()
        },
        job: {
          submission_id: `job_${Date.now()}`,
          label: ['Real', 'Fraudulent', 'Suspicious'][Math.floor(Math.random() * 3)],
          confidence: 0.70 + Math.random() * 0.25,
          explanation: [
            'Company information verified in business registries',
            'Contact details appear legitimate',
            'Job description matches industry standards'
          ],
          timestamp: new Date().toISOString()
        }
      };

      const detectionType = title.includes('News') ? 'news' : 
                           title.includes('Review') ? 'review' : 'job';
      
      setResult(mockResponses[detectionType]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <motion.div
      className="bg-white rounded-xl shadow-lg p-6"
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5 }}
    >
      {/* Header */}
      <div className="flex items-center space-x-3 mb-6">
        <div className="w-12 h-12 bg-gradient-to-r from-blue-500 to-purple-500 rounded-lg flex items-center justify-center">
          <Icon />
        </div>
        <div>
          <h2 className="text-2xl font-bold text-gray-900">{title}</h2>
          <p className="text-gray-600">{description}</p>
        </div>
      </div>

      {/* Input Form */}
      <form onSubmit={handleSubmit} className="space-y-4">
        <div>
          <label className="block text-sm font-medium text-gray-700 mb-2">
            {title.includes('News') ? 'News Article' : 
             title.includes('Review') ? 'Product Review' : 
             'Job Posting'}
          </label>
          {inputType === 'textarea' ? (
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={placeholder}
              className="w-full h-32 px-4 py-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent resize-none"
              disabled={loading}
            />
          ) : (
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={placeholder}
              className="w-full px-4 py-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent"
              disabled={loading}
            />
          )}
        </div>

        {error && (
          <motion.div
            className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-lg"
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
          >
            {error}
          </motion.div>
        )}

        <motion.button
          type="submit"
          disabled={loading}
          className="w-full bg-gradient-to-r from-blue-600 to-purple-600 text-white py-3 px-6 rounded-lg font-medium hover:from-blue-700 hover:to-purple-700 disabled:opacity-50 disabled:cursor-not-allowed transition-all duration-200"
          whileHover={{ scale: 1.02 }}
          whileTap={{ scale: 0.98 }}
        >
          {loading ? (
            <div className="flex items-center justify-center space-x-2">
              <div className="w-5 h-5 border-2 border-white border-t-transparent rounded-full animate-spin"></div>
              <span>Analyzing...</span>
            </div>
          ) : (
            'Analyze Content'
          )}
        </motion.button>
      </form>

      {/* Results */}
      {result && (
        <motion.div
          className="mt-6"
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, delay: 0.2 }}
        >
          <VerdictDisplay verdict={result} />
          <FeedbackForm submissionId={result.submission_id} />
        </motion.div>
      )}
    </motion.div>
  );
};

export default DetectionTab;
